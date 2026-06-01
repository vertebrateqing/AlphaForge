"""Generate LLM feedback from backtest results.

Feedback informs the next mutation or crossover by explaining:
  - What worked / what didn't
  - Whether the hypothesis was supported by data
  - Specific suggestions for improvement
  - Complexity warning if factor is over-engineered
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from app.alpha_research.trajectory import BacktestMetrics, FactorSpec, StrategyTrajectory

logger = logging.getLogger(__name__)

FEEDBACK_SYSTEM_PROMPT = """You are a senior quantitative researcher reviewing A-share factor research results.

Given a hypothesis, its factors, and backtest metrics, provide structured feedback.

Rules:
- Be specific: reference actual metric values
- Flag complexity: if expression uses >6 features or seems overfit, warn
- Suggest a concrete alternative direction if results are poor
- RankIC > 0.03 is promising; > 0.05 is strong; < 0.01 is weak
- ICIR > 0.3 indicates stability; < 0.1 suggests noisy factor

Output JSON:
{
  "observations": "What the metrics show factually",
  "hypothesis_feedback": "Was the hypothesis supported? Why/why not?",
  "new_hypothesis": "One concrete alternative direction to explore next",
  "reasoning": "Brief justification",
  "complexity_warning": "null or description of overfitting concern",
  "replace_best": true/false
}"""


@dataclass
class FeedbackResult:
    observations:        str  = ""
    hypothesis_feedback: str  = ""
    new_hypothesis:      str  = ""
    reasoning:           str  = ""
    complexity_warning:  str  = ""
    replace_best:        bool = False

    def to_text(self) -> str:
        parts = [
            f"Observations: {self.observations}",
            f"Hypothesis: {self.hypothesis_feedback}",
            f"Complexity: {self.complexity_warning}" if self.complexity_warning else "",
            f"Next direction: {self.new_hypothesis}",
        ]
        return "\n".join(p for p in parts if p)


class FeedbackGenerator:
    """Generate structured feedback from backtest results using Claude."""

    def __init__(self, anthropic_client: Any | None = None) -> None:
        self._client = anthropic_client

    def generate(
        self,
        trajectory: StrategyTrajectory,
        best_metrics: BacktestMetrics | None = None,
    ) -> FeedbackResult:
        """Generate feedback for a completed trajectory."""
        if self._client is None:
            return self._fallback_feedback(trajectory)

        user_msg = self._build_prompt(trajectory, best_metrics)
        for attempt in range(3):
            try:
                resp = self._client.messages.create(
                    model="claude-opus-4-7",
                    max_tokens=1024,
                    system=FEEDBACK_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_msg}],
                )
                return self._parse(resp.content[0].text)
            except Exception as exc:
                logger.warning("Feedback attempt %d failed: %s", attempt + 1, exc)

        return self._fallback_feedback(trajectory)

    def _build_prompt(
        self,
        traj: StrategyTrajectory,
        best: BacktestMetrics | None,
    ) -> str:
        m = traj.metrics
        factor_lines = "\n".join(
            f"  {f.name}: {f.expression or f.description}" for f in traj.factors[:3]
        )
        metrics_text = (
            f"IC={m.ic:.4f}, RankIC={m.rank_ic:.4f}, "
            f"ICIR={m.ic_ir:.3f}, RankICIR={m.rank_ic_ir:.3f}, "
            f"IC_win_rate={m.ic_win_rate:.1%}, "
            f"Ann_ret={m.annualized_return:.1%}, MaxDD={m.max_drawdown:.1%}"
        )
        comparison = ""
        if best and best.is_valid():
            comparison = (
                f"\nBest so far: RankIC={best.rank_ic:.4f}, "
                f"ICIR={best.ic_ir:.3f}, Ann_ret={best.annualized_return:.1%}"
            )

        complexity = self._check_complexity(traj.factors)

        return (
            f"Hypothesis: {traj.hypothesis}\n\n"
            f"Factors tested:\n{factor_lines}\n\n"
            f"Metrics: {metrics_text}{comparison}\n\n"
            f"{complexity}"
        )

    def _check_complexity(self, factors: list[FactorSpec]) -> str:
        warnings = []
        for f in factors:
            expr = f.expression or ""
            # Rough feature count by counting variable names
            feature_count = sum(
                1 for kw in ["close", "open", "high", "low", "volume", "amount"]
                if kw in (f.code + expr)
            )
            if feature_count > 6:
                warnings.append(f"{f.name} uses {feature_count} features (limit=6)")
            if len(expr) > 150:
                warnings.append(f"{f.name} expression is {len(expr)} chars (limit=150)")
        if warnings:
            return "Complexity warnings: " + "; ".join(warnings) + "\n"
        return ""

    def _parse(self, raw: str) -> FeedbackResult:
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            return FeedbackResult(observations=raw[:200])
        try:
            d = json.loads(json_match.group(0))
            return FeedbackResult(
                observations        = d.get("observations", ""),
                hypothesis_feedback = d.get("hypothesis_feedback", ""),
                new_hypothesis      = d.get("new_hypothesis", ""),
                reasoning           = d.get("reasoning", ""),
                complexity_warning  = d.get("complexity_warning") or "",
                replace_best        = bool(d.get("replace_best", False)),
            )
        except json.JSONDecodeError:
            return FeedbackResult(observations=raw[:200])

    def _fallback_feedback(self, traj: StrategyTrajectory) -> FeedbackResult:
        m = traj.metrics
        if m.rank_ic > 0.04:
            obs = f"RankIC={m.rank_ic:.4f} shows promising predictive power."
            fb  = "Hypothesis partially supported. Consider refining factor timing."
            nxt = "Explore combining this signal with volume confirmation."
            rep = m.rank_ic > 0.05
        elif m.rank_ic > 0.01:
            obs = f"RankIC={m.rank_ic:.4f} is weak but positive."
            fb  = "Hypothesis has marginal support. Signal may be too noisy."
            nxt = "Try extending lookback period or applying volatility adjustment."
            rep = False
        else:
            obs = f"RankIC={m.rank_ic:.4f} shows no predictive power."
            fb  = "Hypothesis not supported. Factor does not predict returns."
            nxt = "Explore mean-reversion characteristics or volume-price divergence."
            rep = False

        return FeedbackResult(
            observations=obs,
            hypothesis_feedback=fb,
            new_hypothesis=nxt,
            reasoning="Based on RankIC threshold analysis.",
            replace_best=rep,
        )
