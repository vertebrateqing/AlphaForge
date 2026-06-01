"""Crossover operator: combine two parent trajectories into a hybrid hypothesis.

Principle: find complementary strengths across two strategies from
different research directions, synthesize a hypothesis that captures both.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.alpha_research.trajectory import StrategyTrajectory

logger = logging.getLogger(__name__)

CROSSOVER_SYSTEM_PROMPT = """You are a senior quantitative researcher combining two A-share trading strategies.

Your task: given two parent strategies, create a HYBRID hypothesis that:
- Captures the complementary strengths of both parents
- Is not simply the average — find genuine synergies
- Avoids inheriting the weaknesses of either parent

Output JSON:
{
  "hypothesis": "Concise hybrid hypothesis",
  "fusion_logic": "How the two strategies complement each other",
  "innovation": "What's genuinely new in this combination",
  "expected_benefits": "Why this should outperform either parent",
  "reasoning": "Justification"
}"""

_FALLBACK_CROSSOVER = {
    "hypothesis": "Stocks with positive momentum AND improving volume efficiency exhibit compounding alpha",
    "fusion_logic": "Momentum captures direction; volume efficiency captures quality of move",
    "innovation": "Volume-adjusted momentum filters out low-conviction breakouts",
    "expected_benefits": "Higher IC stability by combining price and volume signals",
    "reasoning": "Two independent signals provide orthogonal information",
}


class CrossoverOperator:
    """Combine two parent trajectories into a hybrid strategy."""

    def __init__(self, anthropic_client: Any | None = None) -> None:
        self._client = anthropic_client

    def generate(
        self,
        parents: list[StrategyTrajectory],
        use_detailed_prompt: bool = True,
    ) -> dict[str, str]:
        """Generate crossover hypothesis from 2+ parent trajectories."""
        if len(parents) < 2:
            raise ValueError("Crossover requires at least 2 parents")

        if self._client is None:
            return self._fallback(parents)

        user_msg = self._build_prompt(parents[:2], use_detailed_prompt)
        try:
            resp = self._client.messages.create(
                model="claude-opus-4-7",
                max_tokens=1024,
                system=CROSSOVER_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            result = self._parse(resp.content[0].text)
            if result:
                return result
        except Exception as exc:
            logger.warning("Crossover LLM failed: %s", exc)

        return self._fallback(parents)

    def _build_prompt(
        self, parents: list[StrategyTrajectory], detailed: bool
    ) -> str:
        summaries = []
        for i, p in enumerate(parents):
            m = p.metrics
            factors_text = "; ".join(
                f"{f.name}({f.expression or f.description[:40]})"
                for f in p.factors[:3]
            )
            metrics = (
                f"RankIC={m.rank_ic:.4f}, ICIR={m.ic_ir:.3f}, "
                f"AnnRet={m.annualized_return:.1%}"
            )
            summaries.append(
                f"Parent {i+1} [dir={p.direction_id}]: {p.hypothesis}\n"
                f"  Factors: {factors_text}\n"
                f"  Metrics: {metrics}"
            )

        return (
            "\n\n".join(summaries) + "\n\n"
            "Create a hybrid hypothesis that combines the best elements of both parents."
        )

    def _parse(self, raw: str) -> dict[str, str] | None:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
            if d.get("hypothesis"):
                return {k: d.get(k, "") for k in (
                    "hypothesis", "fusion_logic", "innovation",
                    "expected_benefits", "reasoning",
                )}
        except json.JSONDecodeError:
            pass
        return None

    def _fallback(self, parents: list[StrategyTrajectory]) -> dict[str, str]:
        hyp = (
            f"Combine '{parents[0].hypothesis[:60]}' with "
            f"'{parents[1].hypothesis[:60]}' for compound alpha"
        )
        result = dict(_FALLBACK_CROSSOVER)
        result["hypothesis"] = hyp
        return result
