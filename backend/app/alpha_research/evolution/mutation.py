"""Mutation operator: generate orthogonal factor hypotheses from a parent trajectory.

Core principle: the new hypothesis must explore an independent direction
from the parent — low correlation with existing factors, different mechanism.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.alpha_research.trajectory import StrategyTrajectory

logger = logging.getLogger(__name__)

MUTATION_SYSTEM_PROMPT = """You are a quantitative finance researcher specializing in A-share market factor discovery.

Your task: given a parent strategy and its results, generate an ORTHOGONAL new hypothesis.

Orthogonal means:
- Explores a fundamentally different market mechanism
- Low expected correlation with parent factors
- Avoids repeating what has already been tested

Output JSON:
{
  "hypothesis": "Concise, testable hypothesis statement",
  "reasoning": "Why this direction is promising and orthogonal to parent",
  "observation": "Empirical observation that motivates this hypothesis",
  "direction": "One of: momentum, reversal, volume, volatility, quality, sentiment"
}"""

# Fallback hypotheses indexed by direction keyword found in parent
_FALLBACK_BY_DIRECTION: dict[str, dict[str, str]] = {
    "momentum": {
        "hypothesis": "Stocks with high short-term volatility relative to long-term volatility exhibit mean-reversion behavior",
        "reasoning": "Volatility ratio captures regime change; orthogonal to pure momentum",
        "observation": "Volatility expansion often precedes reversals in A-shares",
        "direction": "volatility",
    },
    "volatility": {
        "hypothesis": "Unusual volume concentration in recent sessions predicts directional continuation",
        "reasoning": "Volume clustering signals informed trading; independent of price volatility",
        "observation": "Smart money accumulation leaves volume footprints",
        "direction": "volume",
    },
    "volume": {
        "hypothesis": "Stocks recovering from recent drawdowns with improving breadth show alpha",
        "reasoning": "Drawdown recovery captures quality and resilience; different from raw volume",
        "observation": "Mean reversion after sentiment-driven selloffs is persistent in A-shares",
        "direction": "reversal",
    },
    "reversal": {
        "hypothesis": "Stocks with consistent earnings growth relative to price momentum generate alpha",
        "reasoning": "Quality growth at reasonable price; orthogonal to pure reversal",
        "observation": "Growth-momentum divergence is a reliable signal",
        "direction": "quality",
    },
}
_FALLBACK_DEFAULT = {
    "hypothesis": "Stocks with improving price-volume efficiency (lower amortized cost per unit traded) exhibit upward drift",
    "reasoning": "Price efficiency is orthogonal to most common factors",
    "observation": "Market microstructure improvements precede price appreciation",
    "direction": "sentiment",
}


class MutationOperator:
    """Generate orthogonal hypothesis from a parent trajectory."""

    def __init__(self, anthropic_client: Any | None = None) -> None:
        self._client = anthropic_client

    def generate(
        self,
        parent: StrategyTrajectory,
        use_detailed_prompt: bool = True,
    ) -> dict[str, str]:
        """Generate mutation hypothesis.

        Returns dict with keys: hypothesis, reasoning, observation, direction.
        """
        if self._client is None:
            return self._fallback(parent)

        user_msg = self._build_prompt(parent, use_detailed_prompt)
        try:
            resp = self._client.messages.create(
                model="claude-opus-4-7",
                max_tokens=1024,
                system=MUTATION_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            result = self._parse(resp.content[0].text)
            if result:
                return result
        except Exception as exc:
            logger.warning("Mutation LLM failed: %s", exc)

        return self._fallback(parent)

    def _build_prompt(self, parent: StrategyTrajectory, detailed: bool) -> str:
        m = parent.metrics
        factor_lines = "\n".join(
            f"  - {f.name}: {f.expression or f.description} [{f.hypothesis}]"
            for f in parent.factors[:5]
        )
        metrics_line = (
            f"IC={m.ic:.4f}, RankIC={m.rank_ic:.4f}, ICIR={m.ic_ir:.3f}, "
            f"IC_win_rate={m.ic_win_rate:.1%}, AnnRet={m.annualized_return:.1%}"
        )
        feedback_line = f"Feedback: {parent.feedback[:300]}" if parent.feedback else ""

        if detailed:
            return (
                f"Parent hypothesis: {parent.hypothesis}\n\n"
                f"Parent factors:\n{factor_lines}\n\n"
                f"Backtest results: {metrics_line}\n"
                f"{feedback_line}\n\n"
                "Generate a NEW hypothesis that explores an orthogonal direction. "
                "The new factors should have low correlation with the parent factors above."
            )
        return (
            f"Parent hypothesis: {parent.hypothesis}\n"
            f"Parent factors: {', '.join(f.name for f in parent.factors[:3])}\n\n"
            "Generate an orthogonal new hypothesis."
        )

    def _parse(self, raw: str) -> dict[str, str] | None:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
            if d.get("hypothesis"):
                return {
                    "hypothesis":  d.get("hypothesis", ""),
                    "reasoning":   d.get("reasoning", ""),
                    "observation": d.get("observation", ""),
                    "direction":   d.get("direction", ""),
                }
        except json.JSONDecodeError:
            pass
        return None

    def _fallback(self, parent: StrategyTrajectory) -> dict[str, str]:
        hyp_lower = parent.hypothesis.lower()
        for keyword, tmpl in _FALLBACK_BY_DIRECTION.items():
            if keyword in hyp_lower:
                return dict(tmpl)
        return dict(_FALLBACK_DEFAULT)
