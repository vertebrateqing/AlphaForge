"""Factor code generation via Claude API.

The LLM receives a research hypothesis and generates:
  1. A list of FactorSpec objects with Python code
  2. Each factor is a pure function: (bars: pd.DataFrame) -> pd.Series

Design principles (based on QuantaAlpha architecture):
  - Simplicity constraint: expressions ≤ 150 chars, ≤ 6 base features
  - Grounded in available OHLCV data only (no look-forward)
  - Economic justification required alongside code
  - Generated code is sandboxed and validated before acceptance
"""

from __future__ import annotations

import ast
import json
import logging
import re
import textwrap
from typing import Any

import numpy as np
import pandas as pd

from app.alpha_research.trajectory import FactorSpec

logger = logging.getLogger(__name__)

# ── Available operations documented for the LLM ───────────────────────────
# Describes exactly what operations are available in generated factor code.
AVAILABLE_OPS_DOC = """
Available variables in each bar row (pd.DataFrame with columns):
  close, open, high, low, volume, amount
  (All are pd.Series aligned by date index, forward-adjusted prices)

Available pandas/numpy operations:
  Temporal:   .shift(n), .rolling(n).mean(), .rolling(n).std(),
              .rolling(n).min(), .rolling(n).max(), .ewm(span=n).mean(),
              .diff(n), .pct_change(n)
  Math:       np.log(), np.log1p(), np.abs(), np.sign(), np.clip()
  Rank:       .rank(pct=True)  [cross-sectional rank within a rolling window]
  Arithmetic: +, -, *, /  between Series

Constraints (to avoid overfitting):
  - Use at most 6 base features (close, open, high, low, volume, amount)
  - Expression should be conceptually simple
  - No look-ahead: never use future data
  - Return a pd.Series indexed the same as `bars`
"""

# ── System prompt for factor generation ───────────────────────────────────
FACTOR_SYSTEM_PROMPT = """You are a quantitative finance researcher specializing in A-share (Chinese stock market) factor design.

Your task: given a research hypothesis, generate 1-3 quantitative factors that test it.

Rules:
1. Each factor must be a Python function with signature:
   def compute(bars: pd.DataFrame) -> pd.Series:
2. Use only the available operations listed; no external imports
3. Every factor needs an economic rationale
4. Keep expressions simple (≤150 chars conceptually, ≤6 base features)
5. The function must return a pd.Series with same length as input
6. No lookahead bias: only use data from bars.index[i] and earlier

Output JSON format:
{
  "factors": [
    {
      "name": "factor_name_snake_case",
      "description": "One sentence description",
      "hypothesis": "Why this factor should predict future returns",
      "expression": "compact math expression e.g. close/MA(close,20)-1",
      "code": "def compute(bars):\\n    close = bars['close']\\n    ...\\n    return result"
    }
  ]
}"""

# ── Fallback factors when LLM unavailable ────────────────────────────────
_FALLBACK_TEMPLATES: list[dict[str, str]] = [
    {
        "name": "price_momentum_20d",
        "description": "20-day price momentum",
        "hypothesis": "Stocks with strong recent performance tend to continue outperforming in the short term",
        "expression": "close/close.shift(20) - 1",
        "code": textwrap.dedent("""
            def compute(bars):
                close = bars['close'].astype(float)
                return close / close.shift(20) - 1
        """).strip(),
    },
    {
        "name": "volume_price_trend",
        "description": "Volume-weighted price trend",
        "hypothesis": "Rising prices accompanied by increasing volume signal stronger conviction",
        "expression": "(close/close.shift(5)-1) * (volume/volume.rolling(20).mean())",
        "code": textwrap.dedent("""
            def compute(bars):
                close = bars['close'].astype(float)
                volume = bars['volume'].astype(float)
                price_ret = close / close.shift(5) - 1
                vol_ratio = volume / volume.rolling(20).mean()
                return price_ret * vol_ratio
        """).strip(),
    },
    {
        "name": "high_low_breakout",
        "description": "Price position relative to recent range",
        "hypothesis": "Stocks trading near their 20-day high are in uptrends with strong momentum",
        "expression": "(close - low.rolling(20).min()) / (high.rolling(20).max() - low.rolling(20).min())",
        "code": textwrap.dedent("""
            def compute(bars):
                close = bars['close'].astype(float)
                high  = bars['high'].astype(float)
                low   = bars['low'].astype(float)
                rng = high.rolling(20).max() - low.rolling(20).min()
                return (close - low.rolling(20).min()) / rng.replace(0, np.nan)
        """).strip(),
    },
]


class FactorCodeValidator:
    """Validate and sandbox-execute generated factor code."""

    # Banned patterns that could cause issues
    _BANNED = re.compile(
        r"\b(import|exec|eval|open|__import__|subprocess|os\.|sys\.)\b"
    )

    def validate_syntax(self, code: str) -> tuple[bool, str]:
        """Check Python syntax is valid."""
        try:
            ast.parse(code)
            return True, ""
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

    def validate_safety(self, code: str) -> tuple[bool, str]:
        """Reject code with dangerous patterns."""
        if self._BANNED.search(code):
            return False, "Code contains banned operations"
        return True, ""

    def validate_execution(
        self, code: str, sample_bars: pd.DataFrame
    ) -> tuple[bool, str, pd.Series | None]:
        """Execute code against sample bars and check output shape."""
        ok, err = self.validate_syntax(code)
        if not ok:
            return False, err, None
        ok, err = self.validate_safety(code)
        if not ok:
            return False, err, None

        namespace: dict[str, Any] = {"pd": pd, "np": np}
        try:
            exec(code, namespace)  # noqa: S102
            compute_fn = namespace.get("compute")
            if compute_fn is None:
                return False, "No 'compute' function found", None
            result = compute_fn(sample_bars)
            if not isinstance(result, pd.Series):
                return False, f"Expected pd.Series, got {type(result)}", None
            if len(result) != len(sample_bars):
                return False, f"Length mismatch: {len(result)} vs {len(sample_bars)}", None
            return True, "", result
        except Exception as e:
            return False, f"Execution error: {e}", None


class FactorCoder:
    """Generate factor code from hypothesis using Claude API."""

    def __init__(self, anthropic_client: Any | None = None) -> None:
        self._client = anthropic_client
        self._validator = FactorCodeValidator()

    def generate(
        self,
        hypothesis: str,
        reasoning: str = "",
        n_factors: int = 2,
        sample_bars: pd.DataFrame | None = None,
    ) -> list[FactorSpec]:
        """Generate factor code for a research hypothesis.

        Args:
            hypothesis: Research hypothesis to test.
            reasoning: Supporting reasoning / justification.
            n_factors: Number of factors to generate (1-3).
            sample_bars: Optional sample OHLCV DataFrame for validation.

        Returns:
            List of validated FactorSpec objects.
        """
        if self._client is None:
            logger.warning("No LLM client, using fallback factors")
            return self._fallback_factors(hypothesis, n_factors)

        user_msg = self._build_user_message(hypothesis, reasoning, n_factors)

        try:
            response = self._client.messages.create(
                model="claude-opus-4-7",
                max_tokens=2048,
                system=FACTOR_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = response.content[0].text
            specs = self._parse_response(raw)
        except Exception as exc:
            logger.error("LLM factor generation failed: %s", exc)
            return self._fallback_factors(hypothesis, n_factors)

        # Validate and filter
        validated: list[FactorSpec] = []
        for spec in specs:
            if sample_bars is not None and not sample_bars.empty:
                ok, err, _ = self._validator.validate_execution(spec.code, sample_bars)
                if not ok:
                    logger.warning("Factor %s failed validation: %s", spec.name, err)
                    # Attempt auto-fix via LLM
                    fixed = self._attempt_fix(spec, err, sample_bars)
                    if fixed:
                        validated.append(fixed)
                    continue
            else:
                ok, err = self._validator.validate_syntax(spec.code)
                if not ok:
                    logger.warning("Factor %s syntax error: %s", spec.name, err)
                    continue
                ok, err = self._validator.validate_safety(spec.code)
                if not ok:
                    logger.warning("Factor %s safety check: %s", spec.name, err)
                    continue
            validated.append(spec)

        if not validated:
            logger.warning("All generated factors failed validation, using fallback")
            return self._fallback_factors(hypothesis, n_factors)

        return validated[:n_factors]

    def _build_user_message(self, hypothesis: str, reasoning: str, n_factors: int) -> str:
        parts = [
            f"Research hypothesis: {hypothesis}",
            f"Supporting reasoning: {reasoning}" if reasoning else "",
            f"Generate {n_factors} factor(s) that test this hypothesis.",
            "",
            "Available data and operations:",
            AVAILABLE_OPS_DOC,
        ]
        return "\n".join(p for p in parts if p is not None)

    def _parse_response(self, raw: str) -> list[FactorSpec]:
        # Extract JSON block
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not json_match:
                logger.warning("No JSON found in LLM response")
                return []
            json_str = json_match.group(0)

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning("JSON parse error: %s", e)
            return []

        specs = []
        for fd in data.get("factors", []):
            if not fd.get("name") or not fd.get("code"):
                continue
            specs.append(FactorSpec(
                name        = fd["name"],
                description = fd.get("description", ""),
                hypothesis  = fd.get("hypothesis", ""),
                code        = fd["code"].strip(),
                expression  = fd.get("expression", ""),
            ))
        return specs

    def _attempt_fix(
        self, spec: FactorSpec, error: str, sample_bars: pd.DataFrame
    ) -> FactorSpec | None:
        """Ask LLM to fix a broken factor."""
        if self._client is None:
            return None
        fix_prompt = (
            f"The following factor code has an error:\n\n"
            f"```python\n{spec.code}\n```\n\n"
            f"Error: {error}\n\n"
            f"Fix the code. Return only the corrected Python function, no explanation."
        )
        try:
            response = self._client.messages.create(
                model="claude-opus-4-7",
                max_tokens=512,
                messages=[{"role": "user", "content": fix_prompt}],
            )
            raw = response.content[0].text
            code_match = re.search(r"```python\s*(.*?)\s*```", raw, re.DOTALL)
            fixed_code = code_match.group(1) if code_match else raw.strip()
            ok, err, _ = self._validator.validate_execution(fixed_code, sample_bars)
            if ok:
                return FactorSpec(
                    name=spec.name, description=spec.description,
                    hypothesis=spec.hypothesis, code=fixed_code,
                    expression=spec.expression,
                )
        except Exception as exc:
            logger.debug("Factor fix attempt failed: %s", exc)
        return None

    def _fallback_factors(self, hypothesis: str, n: int) -> list[FactorSpec]:
        """Return pre-defined fallback factors when LLM is unavailable."""
        result = []
        for tmpl in _FALLBACK_TEMPLATES[:n]:
            result.append(FactorSpec(
                name        = tmpl["name"],
                description = tmpl["description"],
                hypothesis  = hypothesis or tmpl["hypothesis"],
                code        = tmpl["code"],
                expression  = tmpl["expression"],
            ))
        return result
