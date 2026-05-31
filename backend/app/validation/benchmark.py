"""Benchmark comparator for factor/strategy validation."""

from __future__ import annotations

import logging
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats  # type: ignore[import]

from app.schemas.validation import BenchmarkReport

logger = logging.getLogger(__name__)


def _benchmark_verdict(
    annualized_excess: float,
    ir: float,
) -> Literal["strong", "moderate", "weak", "invalid"]:
    """Determine benchmark comparison verdict.

    strong:   excess>0.10 AND IR>0.8
    moderate: excess>0.05 AND IR>0.4
    weak:     excess>0  AND IR>0
    invalid:  otherwise
    """
    if annualized_excess > 0.10 and ir > 0.8:
        return "strong"
    if annualized_excess > 0.05 and ir > 0.4:
        return "moderate"
    if annualized_excess > 0.0 and ir > 0.0:
        return "weak"
    return "invalid"


class BenchmarkComparator:
    """Compare strategy returns against a market benchmark."""

    def compare(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> BenchmarkReport:
        """Compute excess return, tracking error, IR, beta, alpha.

        Args:
            strategy_returns: Daily returns (index = date).
            benchmark_returns: Benchmark daily returns (index = date).

        Returns:
            BenchmarkReport with annualized metrics.
        """
        common = strategy_returns.index.intersection(benchmark_returns.index)
        if len(common) < 2:
            return self._empty_report()

        s = strategy_returns.loc[common].astype(float)
        b = benchmark_returns.loc[common].astype(float)

        excess = s - b
        annualized_excess = float(excess.mean() * 252)
        tracking_error = float(excess.std(ddof=1) * math.sqrt(252))
        ir = annualized_excess / tracking_error if tracking_error > 1e-10 else 0.0

        # OLS: strategy = alpha + beta * benchmark
        try:
            slope, intercept, _, _, _ = stats.linregress(b.values, s.values)
            beta = float(slope)
            alpha = float(intercept * 252)  # annualised alpha
        except Exception:
            beta = 1.0
            alpha = 0.0

        # Build excess return series
        cum_excess = (1.0 + excess).cumprod() - 1.0
        excess_series = [
            {"date": str(d), "excess": float(e), "cum_excess": float(c)}
            for d, e, c in zip(common, excess.values, cum_excess.values)
        ]

        verdict = _benchmark_verdict(annualized_excess, ir)

        return BenchmarkReport(
            annualized_excess_return=annualized_excess,
            tracking_error=tracking_error,
            information_ratio=ir,
            beta=beta,
            alpha=alpha,
            excess_return_series=excess_series,
            verdict=verdict,
        )

    def _empty_report(self) -> BenchmarkReport:
        return BenchmarkReport(
            annualized_excess_return=0.0,
            tracking_error=0.0,
            information_ratio=0.0,
            beta=1.0,
            alpha=0.0,
            excess_return_series=[],
            verdict="invalid",
        )
