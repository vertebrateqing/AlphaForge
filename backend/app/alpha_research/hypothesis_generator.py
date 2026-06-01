"""HypothesisGenerator: history-aware, iterative research hypothesis generation.

Replaces the stateless hypothesis generation with a history-driven approach:
each call receives prior rounds (hypothesis + IC + feedback), enabling genuine
iterative improvement rather than re-exploring the same search space.

Gracefully degrades to hard-coded fallbacks when no LLM client is available.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

# ── LLM prompts ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are a quantitative researcher generating testable A-share factor hypotheses. "
    "Use prior round results to explore genuinely new directions — "
    "do not repeat what has already been tested.\n\n"
    "Output JSON with exactly these fields:\n"
    '{\n'
    '  "hypothesis": "one concise testable statement",\n'
    '  "concise_observation": "empirical observation motivating this",\n'
    '  "concise_justification": "why it should predict returns",\n'
    '  "concise_knowledge": "domain knowledge applied",\n'
    '  "concise_specification": "technical constraints / implementation hints"\n'
    '}'
)

# Per-phase fallback templates so the generator always returns something sensible
_FALLBACK_BY_PHASE: dict[str, dict[str, str]] = {
    "original": {
        "hypothesis": "Stocks with strong 20-day price momentum continue to outperform in the near term",
        "concise_observation": "Short-term momentum persists in A-share markets",
        "concise_justification": "Herding behaviour among retail investors amplifies momentum",
        "concise_knowledge": "Price momentum is a well-documented anomaly across global markets",
        "concise_specification": "close/close.shift(20)-1; use top-decile as long signal",
    },
    "mutation": {
        "hypothesis": "Volume-weighted price momentum is more predictive than plain price momentum",
        "concise_observation": "High-volume moves carry more information than low-volume drifts",
        "concise_justification": "Informed traders tend to accumulate before price discovery",
        "concise_knowledge": "Volume-price divergence is a classic technical signal",
        "concise_specification": "multiply momentum by volume_ratio (vol/vol_ma20)",
    },
    "crossover": {
        "hypothesis": "Combining price momentum and volatility regime creates a more robust signal",
        "concise_observation": "Momentum is suppressed in high-volatility regimes",
        "concise_justification": "Risk-averse investors reduce momentum chasing when volatility spikes",
        "concise_knowledge": "Volatility-adjusted momentum improves Sharpe across regimes",
        "concise_specification": "momentum_20d / volatility_20d, winsorized at 3 MAD",
    },
}


@dataclass
class HypothesisContext:
    """One round of prior work passed to the LLM as context."""
    hypothesis:   str
    factor_names: list[str]
    rank_ic:      float
    ic_ir:        float
    feedback:     str
    phase:        str   # "original" | "mutation" | "crossover"
    round_idx:    int


@dataclass
class GeneratedHypothesis:
    """Structured output of one hypothesis generation call."""
    hypothesis:            str
    concise_observation:   str
    concise_justification: str
    concise_knowledge:     str
    concise_specification: str


class HypothesisGenerator:
    """Generates research hypotheses with full history context.

    Gracefully degrades when no LLM client is available, returning
    sensible fallback hypotheses so the pipeline can continue.
    """

    def __init__(
        self,
        anthropic_client: Any | None = None,
        max_history_rounds: int = 6,
    ) -> None:
        self._client = anthropic_client
        self.max_history_rounds = max_history_rounds

    # ── Public API ────────────────────────────────────────────────────────

    def generate(
        self,
        research_direction: str,
        history: list[HypothesisContext],
        phase: Literal["original", "mutation", "crossover"] = "original",
        parent_hypothesis: str = "",
        extra_guidance: str = "",
    ) -> GeneratedHypothesis:
        """Generate a new hypothesis.

        Args:
            research_direction: High-level direction string for this run.
            history:            Previous rounds for this direction, most recent first.
                                Truncated to max_history_rounds internally.
            phase:              Current evolution phase.
            parent_hypothesis:  Parent hypothesis for mutation/crossover phases.
            extra_guidance:     Any additional free-text guidance to include.

        Returns:
            GeneratedHypothesis with all five fields populated.
        """
        if self._client is None:
            logger.debug("No LLM client, using fallback hypothesis")
            return self._fallback(research_direction, phase)

        # Truncate history
        truncated = history[-self.max_history_rounds:] if len(history) > self.max_history_rounds else history

        system_prompt, user_prompt = self._build_prompt(
            direction=research_direction,
            history=truncated,
            phase=phase,
            parent_hypothesis=parent_hypothesis,
        )

        if extra_guidance:
            user_prompt += f"\n\nAdditional guidance: {extra_guidance}"

        try:
            response = self._client.messages.create(
                model="claude-opus-4-7",
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw = response.content[0].text
            result = self._parse_response(raw)
            if result is not None:
                return result
            logger.warning("HypothesisGenerator: could not parse LLM response, using fallback")
        except Exception as exc:
            logger.warning("HypothesisGenerator LLM call failed: %s", exc)

        return self._fallback(research_direction, phase)

    def _build_prompt(
        self,
        direction: str,
        history: list[HypothesisContext],
        phase: str,
        parent_hypothesis: str,
    ) -> tuple[str, str]:
        """Assemble (system_prompt, user_prompt).

        History is expected to already be truncated to max_history_rounds
        before calling this method.
        """
        # Truncate to max_history_rounds here too in case called directly
        history = history[-self.max_history_rounds:] if len(history) > self.max_history_rounds else history

        # Build history block (most recent last after slicing, reverse for display)
        history_lines: list[str] = []
        for ctx in reversed(history):  # most recent first
            factors_str = ", ".join(ctx.factor_names) if ctx.factor_names else "(none)"
            history_lines.append(
                f"  Round {ctx.round_idx} [{ctx.phase}]: {ctx.hypothesis}\n"
                f"    Factors: {factors_str}\n"
                f"    RankIC={ctx.rank_ic:.4f}, ICIR={ctx.ic_ir:.3f}\n"
                f"    Feedback: {ctx.feedback}"
            )

        history_block = "\n".join(history_lines) if history_lines else "  (no prior rounds)"

        user_parts = [
            f"Research direction: {direction}",
            "",
            f"Prior rounds (most recent first, max {self.max_history_rounds}):",
            history_block,
            "",
            f"Phase: {phase}",
        ]

        if parent_hypothesis and phase in ("mutation", "crossover"):
            user_parts.append(f"Parent hypothesis: {parent_hypothesis}")

        user_parts += [
            "",
            "Generate a NEW hypothesis that diverges from prior attempts.",
            "Output JSON: { hypothesis, concise_observation, concise_justification, "
            "concise_knowledge, concise_specification }",
        ]

        return _SYSTEM_PROMPT, "\n".join(user_parts)

    def _parse_response(self, raw: str) -> GeneratedHypothesis | None:
        """Extract JSON from LLM response and return GeneratedHypothesis.

        Returns None if no valid JSON is found or required fields are missing.
        """
        # Try markdown code block first
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not json_match:
                return None
            json_str = json_match.group(0)

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            return None

        hypothesis = data.get("hypothesis", "").strip()
        if not hypothesis:
            return None

        return GeneratedHypothesis(
            hypothesis            = hypothesis,
            concise_observation   = data.get("concise_observation", "").strip(),
            concise_justification = data.get("concise_justification", "").strip(),
            concise_knowledge     = data.get("concise_knowledge", "").strip(),
            concise_specification = data.get("concise_specification", "").strip(),
        )

    def _fallback(self, direction: str, phase: str) -> GeneratedHypothesis:
        """Return a sensible GeneratedHypothesis without LLM."""
        template = _FALLBACK_BY_PHASE.get(phase, _FALLBACK_BY_PHASE["original"])

        # Incorporate direction into hypothesis text
        hypothesis = template["hypothesis"]
        if direction and direction.lower() not in hypothesis.lower():
            # Prefix direction for context
            hypothesis = f"[{direction}] {hypothesis}"

        return GeneratedHypothesis(
            hypothesis            = hypothesis,
            concise_observation   = template["concise_observation"],
            concise_justification = template["concise_justification"],
            concise_knowledge     = template["concise_knowledge"],
            concise_specification = template["concise_specification"],
        )
