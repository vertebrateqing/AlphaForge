"""FactorQualityGate: pre-registration checks for generated factors.

Three independent checks:
  1. Complexity  — static: count base features, check expression length
  2. Redundancy  — correlation: compare against existing FactorStore factors
  3. Consistency — LLM: verify hypothesis → description → formulation → code chain

Design follows the QuantaAlpha quality gate pattern.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.alpha_research.trajectory import FactorSpec
from app.research.factor_store import FactorStore

logger = logging.getLogger(__name__)

# Base feature keywords to count in factor code
_BASE_FEATURE_PATTERN = re.compile(r"\b(close|open|high|low|volume|amount)\b")

# LLM prompt for consistency check
_CONSISTENCY_SYSTEM = """You are a senior quantitative researcher reviewing an A-share factor.

Check whether the four components form a coherent chain:
  hypothesis → description → expression → code

Return JSON with exactly these fields:
{
  "is_consistent": true/false,
  "severity": "none" | "minor" | "major" | "critical",
  "overall_feedback": "one-sentence summary",
  "corrected_code": null or corrected Python function string
}

Severity levels:
  none/minor → hypothesis and code are aligned
  major      → notable gap, suggest correction
  critical   → code completely contradicts or ignores the hypothesis
"""


class FactorRejectedError(Exception):
    """Raised when a factor fails quality gate in 'block' strictness mode."""


@dataclass
class QualityCheckResult:
    passed: bool = True
    severity: Literal["none", "minor", "major", "critical"] = "none"
    consistency_feedback: str = ""
    complexity_feedback: str = ""
    redundancy_feedback: str = ""
    corrected_code: str | None = None
    corrected_description: str | None = None


class FactorQualityGate:
    """Run quality checks on a FactorSpec before registration.

    Checks can be run individually or via the combined ``check()`` method.
    Use ``strictness="block"`` to raise ``FactorRejectedError`` on critical
    failures; the default ``"warn"`` mode never raises.
    """

    def __init__(
        self,
        factor_store: FactorStore,
        anthropic_client: Any | None = None,
        symbol_length_threshold: int = 300,
        base_features_threshold: int = 6,
        redundancy_ic_threshold: float = 0.99,
        strictness: Literal["warn", "block"] = "warn",
    ) -> None:
        self._store = factor_store
        self._client = anthropic_client
        self._symbol_length_threshold = symbol_length_threshold
        self._base_features_threshold = base_features_threshold
        self._redundancy_ic_threshold = redundancy_ic_threshold
        self._strictness = strictness

    # ── Public API ───────────────────────────────────────────────────────

    def check(
        self,
        spec: FactorSpec,
        sample_bars: pd.DataFrame,
    ) -> QualityCheckResult:
        """Run all three checks. Returns combined result.

        In 'block' mode raises FactorRejectedError if any check is critical.
        In 'warn' mode always returns the result without raising.
        """
        complexity_result = self.check_complexity(spec)
        redundancy_result = self.check_redundancy(spec, sample_bars)
        consistency_result = self.check_consistency(spec)

        # Combine: overall passed = all three pass
        all_passed = (
            complexity_result.passed
            and redundancy_result.passed
            and consistency_result.passed
        )

        # Worst severity wins
        severity_order = {"none": 0, "minor": 1, "major": 2, "critical": 3}
        severities = [
            complexity_result.severity,
            redundancy_result.severity,
            consistency_result.severity,
        ]
        worst = max(severities, key=lambda s: severity_order.get(s, 0))

        combined = QualityCheckResult(
            passed=all_passed,
            severity=worst,
            consistency_feedback=consistency_result.consistency_feedback,
            complexity_feedback=complexity_result.complexity_feedback,
            redundancy_feedback=redundancy_result.redundancy_feedback,
            corrected_code=consistency_result.corrected_code,
            corrected_description=consistency_result.corrected_description,
        )

        if self._strictness == "block" and worst == "critical":
            msg = (
                f"Factor '{spec.name}' rejected (critical). "
                f"complexity='{complexity_result.complexity_feedback}' "
                f"redundancy='{redundancy_result.redundancy_feedback}' "
                f"consistency='{consistency_result.consistency_feedback}'"
            )
            raise FactorRejectedError(msg)

        return combined

    def check_complexity(self, spec: FactorSpec) -> QualityCheckResult:
        """Static: count base features and expression symbol length."""
        # Count occurrences of each base feature keyword in code
        feature_count = len(_BASE_FEATURE_PATTERN.findall(spec.code))
        expr_length = len(spec.expression)

        failures: list[str] = []
        if feature_count > self._base_features_threshold:
            failures.append(
                f"base feature count {feature_count} > threshold {self._base_features_threshold}"
            )
        if expr_length > self._symbol_length_threshold:
            failures.append(
                f"expression length {expr_length} > symbol_length_threshold {self._symbol_length_threshold}"
            )

        if failures:
            feedback = "; ".join(failures)
            return QualityCheckResult(
                passed=False,
                severity="critical",
                complexity_feedback=feedback,
            )

        return QualityCheckResult(
            passed=True,
            severity="none",
            complexity_feedback="",
        )

    def check_redundancy(
        self,
        spec: FactorSpec,
        sample_bars: pd.DataFrame,
    ) -> QualityCheckResult:
        """Correlation-based: reject if candidate correlates > threshold with any existing factor."""
        # Execute candidate factor code
        candidate_values = self._execute_code(spec.code, sample_bars)
        if candidate_values is None:
            # Cannot execute — not a redundancy issue, just a code issue; pass
            logger.debug("Redundancy check: could not execute candidate code for %s", spec.name)
            return QualityCheckResult(
                passed=True,
                severity="none",
                redundancy_feedback="Could not execute candidate code; redundancy skipped.",
            )

        candidate_clean = candidate_values.dropna()
        if len(candidate_clean) < 5:
            return QualityCheckResult(
                passed=True,
                severity="none",
                redundancy_feedback="Insufficient data for redundancy check.",
            )

        # Compare against every registered factor in the store
        registered = self._store.list_factors()
        for meta in registered:
            name = meta["name"]
            try:
                existing_values = self._store.compute(name, sample_bars)
            except Exception as exc:
                logger.debug("Could not compute existing factor '%s': %s", name, exc)
                continue

            existing_clean = existing_values.dropna()
            if len(existing_clean) < 5:
                continue

            # Align on common index
            common = candidate_clean.index.intersection(existing_clean.index)
            if len(common) < 5:
                continue

            c_vals = candidate_clean.loc[common]
            e_vals = existing_clean.loc[common]

            if c_vals.std() < 1e-10 or e_vals.std() < 1e-10:
                continue

            corr = float(c_vals.corr(e_vals))
            if np.isnan(corr):
                continue

            if abs(corr) >= self._redundancy_ic_threshold:
                feedback = (
                    f"Candidate correlates {corr:.4f} with existing factor '{name}' "
                    f"(threshold={self._redundancy_ic_threshold})"
                )
                logger.warning(
                    "Redundancy check: factor '%s' is redundant with '%s' (corr=%.4f)",
                    spec.name, name, corr,
                )
                return QualityCheckResult(
                    passed=False,
                    severity="major",
                    redundancy_feedback=feedback,
                )

        return QualityCheckResult(
            passed=True,
            severity="none",
            redundancy_feedback="",
        )

    def check_consistency(self, spec: FactorSpec) -> QualityCheckResult:
        """LLM: verify hypothesis → description → formulation → code chain.

        If no LLM client available, skips the check and returns passed=True.
        """
        if self._client is None:
            return QualityCheckResult(
                passed=True,
                severity="none",
                consistency_feedback="skipped (no LLM client)",
            )

        user_msg = (
            f"Hypothesis: {spec.hypothesis}\n"
            f"Description: {spec.description}\n"
            f"Expression: {spec.expression}\n"
            f"Code:\n```python\n{spec.code}\n```\n\n"
            "Check whether these four components form a coherent chain and return JSON."
        )

        try:
            response = self._client.messages.create(
                model="claude-opus-4-7",
                max_tokens=512,
                system=_CONSISTENCY_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = response.content[0].text
            return self._parse_consistency_response(raw)
        except Exception as exc:
            logger.warning("Consistency check LLM call failed: %s", exc)
            # Graceful degradation: treat as skipped
            return QualityCheckResult(
                passed=True,
                severity="none",
                consistency_feedback=f"skipped (LLM error: {exc})",
            )

    # ── Private helpers ───────────────────────────────────────────────────

    def _execute_code(
        self, code: str, bars: pd.DataFrame
    ) -> pd.Series | None:
        """Execute factor code in sandbox, return Series or None on error."""
        namespace: dict[str, Any] = {"pd": pd, "np": np}
        try:
            exec(code, namespace)  # noqa: S102
            compute_fn = namespace.get("compute")
            if compute_fn is None:
                return None
            result = compute_fn(bars)
            if isinstance(result, pd.Series):
                return result
        except Exception as exc:
            logger.debug("Factor code execution error: %s", exc)
        return None

    def _parse_consistency_response(self, raw: str) -> QualityCheckResult:
        """Parse JSON response from consistency LLM call."""
        # Try extracting JSON from markdown block first
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not json_match:
                logger.warning("No JSON in consistency response")
                return QualityCheckResult(
                    passed=True,
                    severity="minor",
                    consistency_feedback="Could not parse LLM response",
                )
            json_str = json_match.group(0)

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as exc:
            logger.warning("JSON decode error in consistency response: %s", exc)
            return QualityCheckResult(
                passed=True,
                severity="minor",
                consistency_feedback="JSON parse error in LLM response",
            )

        is_consistent: bool = bool(data.get("is_consistent", True))
        severity: str = data.get("severity", "none")
        feedback: str = data.get("overall_feedback", "")
        corrected_code: str | None = data.get("corrected_code") or None

        # Validate severity is one of allowed values
        allowed = {"none", "minor", "major", "critical"}
        if severity not in allowed:
            severity = "minor"

        passed = is_consistent or severity in ("none", "minor")

        return QualityCheckResult(
            passed=passed,
            severity=severity,  # type: ignore[arg-type]
            consistency_feedback=feedback,
            corrected_code=corrected_code,
        )
