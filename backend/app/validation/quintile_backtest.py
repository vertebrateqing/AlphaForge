"""Quintile (layered) backtest for factor validation."""

from __future__ import annotations

import logging
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats  # type: ignore[import]

from app.backtest.metrics import compute_metrics
from app.schemas.validation import GroupStats, QuintileResult

logger = logging.getLogger(__name__)

_VERDICT_ORDER = {"strong": 3, "moderate": 2, "weak": 1, "invalid": 0}


def _quintile_verdict(
    spread_return: float,
    ls_sharpe: float,
    monotonicity: float,
) -> Literal["strong", "moderate", "weak", "invalid"]:
    """Verdict based on SPEC thresholds.

    strong:   spread>0.20 AND ls_sharpe>1.0 AND mono>0.9
    moderate: spread>0.10 AND ls_sharpe>0.5 AND mono>0.7
    weak:     spread>0.05 AND ls_sharpe>0.2 AND mono>0.4
    invalid:  otherwise
    """
    if spread_return > 0.20 and ls_sharpe > 1.0 and monotonicity > 0.9:
        return "strong"
    if spread_return > 0.10 and ls_sharpe > 0.5 and monotonicity > 0.7:
        return "moderate"
    if spread_return > 0.05 and ls_sharpe > 0.2 and monotonicity > 0.4:
        return "weak"
    return "invalid"


def _get_rebalance_dates(
    dates: list[str],
    freq: Literal["daily", "weekly", "monthly"],
) -> list[str]:
    """Return first trading date for each rebalance period."""
    if freq == "daily":
        return list(dates)

    result: list[str] = []
    if not dates:
        return result

    if freq == "weekly":
        # Use pandas to find first weekday of each ISO week
        dt_index = pd.to_datetime(dates)
        df = pd.DataFrame({"date": dates, "week": dt_index.isocalendar().week.values,
                           "year": dt_index.year})
        result = (
            df.groupby(["year", "week"])["date"].first().sort_values().tolist()
        )
    else:  # monthly
        dt_index = pd.to_datetime(dates)
        df = pd.DataFrame({"date": dates, "month": dt_index.month, "year": dt_index.year})
        result = (
            df.groupby(["year", "month"])["date"].first().sort_values().tolist()
        )

    return result


def _annualized_return_from_nav(nav: np.ndarray, n_days: int) -> float:
    if n_days <= 0 or nav[0] <= 0:
        return 0.0
    total = nav[-1] / nav[0]
    if total <= 0:
        return -1.0
    return float((total ** (252.0 / n_days)) - 1.0)


def _sharpe_from_returns(daily_rets: np.ndarray) -> float:
    if len(daily_rets) < 2:
        return 0.0
    mean_r = float(np.mean(daily_rets))
    std_r = float(np.std(daily_rets, ddof=1))
    if std_r < 1e-10:
        return 0.0
    return float(mean_r / std_r * math.sqrt(252))


def _max_drawdown_from_nav(nav: np.ndarray) -> float:
    if len(nav) == 0:
        return 0.0
    running_max = np.maximum.accumulate(nav)
    dd = (nav - running_max) / running_max
    return float(dd.min())


class QuintileBacktester:
    """Layered backtest: split universe into N groups by score, track returns."""

    def run(
        self,
        factor_name: str,
        scores: pd.DataFrame,
        forward_returns: pd.DataFrame,
        n_groups: int = 5,
        rebalance_freq: Literal["daily", "weekly", "monthly"] = "monthly",
    ) -> QuintileResult:
        """Run quintile backtest.

        Args:
            factor_name: Name for the report.
            scores: DataFrame[date × symbol] of factor scores.
            forward_returns: DataFrame[date × symbol] of 1-day forward returns.
            n_groups: Number of groups (quintiles).
            rebalance_freq: How often to rebalance groups.

        Returns:
            QuintileResult with per-group stats.
        """
        # Align on common dates and symbols
        common_dates = sorted(scores.index.intersection(forward_returns.index))
        common_syms = scores.columns.intersection(forward_returns.columns)

        if not common_dates or len(common_syms) < n_groups:
            return self._empty_result(factor_name, n_groups)

        scores_aligned = scores.loc[common_dates, common_syms]
        returns_aligned = forward_returns.loc[common_dates, common_syms]

        rebalance_dates = _get_rebalance_dates(common_dates, rebalance_freq)

        # Determine group membership for each trading date
        # group_map[date] -> {group_idx: [symbols]}
        current_groups: dict[int, list[str]] = {}
        group_daily_returns: dict[int, list[float]] = {g: [] for g in range(1, n_groups + 1)}
        group_dates: list[str] = []

        rebalance_set = set(rebalance_dates)

        for date in common_dates:
            # Rebalance on schedule
            if date in rebalance_set or not current_groups:
                score_row = scores_aligned.loc[date].dropna()
                if len(score_row) >= n_groups:
                    current_groups = self._split_into_groups(score_row, n_groups)

            if not current_groups:
                continue

            # Compute each group's return on this date
            group_dates.append(date)
            ret_row = returns_aligned.loc[date]
            for g in range(1, n_groups + 1):
                syms = current_groups.get(g, [])
                if syms:
                    valid_rets = ret_row[syms].dropna().values.astype(float)
                    if len(valid_rets) > 0:
                        group_daily_returns[g].append(float(np.mean(valid_rets)))
                    else:
                        group_daily_returns[g].append(0.0)
                else:
                    group_daily_returns[g].append(0.0)

        if not group_dates:
            return self._empty_result(factor_name, n_groups)

        # Build GroupStats for each group
        groups: list[GroupStats] = []
        for g in range(1, n_groups + 1):
            rets = np.array(group_daily_returns[g], dtype=float)
            nav = np.cumprod(1.0 + rets)
            nav = np.concatenate([[1.0], nav])
            nav_dates = [group_dates[0]] + group_dates  # prepend start

            ann_ret = _annualized_return_from_nav(nav, len(rets))
            sharpe = _sharpe_from_returns(rets)
            mdd = _max_drawdown_from_nav(nav)

            nav_series = [
                {"date": d, "nav": float(n)}
                for d, n in zip(nav_dates, nav)
            ]

            groups.append(
                GroupStats(
                    group=g,
                    annualized_return=ann_ret,
                    sharpe_ratio=sharpe,
                    max_drawdown=mdd,
                    nav_series=nav_series,
                )
            )

        # Spread: group1 - groupN annualized return
        ann_returns = [g.annualized_return for g in groups]
        spread_return = float(groups[0].annualized_return - groups[-1].annualized_return)

        # Long-short Sharpe
        g1_rets = np.array(group_daily_returns[1], dtype=float)
        gn_rets = np.array(group_daily_returns[n_groups], dtype=float)
        min_len = min(len(g1_rets), len(gn_rets))
        if min_len > 1:
            ls_rets = g1_rets[:min_len] - gn_rets[:min_len]
            ls_sharpe = _sharpe_from_returns(ls_rets)
        else:
            ls_sharpe = 0.0

        # Monotonicity: spearman(group_rank, annualized_return)
        group_ranks = list(range(1, n_groups + 1))
        if len(set(ann_returns)) > 1:
            mono, _ = stats.spearmanr(group_ranks, ann_returns)
            monotonicity_score = float(mono) if not math.isnan(mono) else 0.0
        else:
            monotonicity_score = 0.0

        # Negate monotonicity because group 1 = top score → should have HIGHER return
        # spearmanr(group_rank, return): if group1 > group5, rank 1 has highest return
        # so we expect NEGATIVE correlation with group number
        # Flip sign: monotonicity=1 means perfect monotone decay (group1 best)
        monotonicity_score = -monotonicity_score

        verdict = _quintile_verdict(spread_return, ls_sharpe, monotonicity_score)

        return QuintileResult(
            factor_name=factor_name,
            n_groups=n_groups,
            groups=groups,
            spread_return=spread_return,
            long_short_sharpe=ls_sharpe,
            monotonicity_score=monotonicity_score,
            verdict=verdict,
        )

    def _split_into_groups(
        self, score_row: pd.Series, n_groups: int
    ) -> dict[int, list[str]]:
        """Split symbols into N groups by score: group 1 = top scores."""
        sorted_syms = score_row.sort_values(ascending=False).index.tolist()
        n = len(sorted_syms)
        groups: dict[int, list[str]] = {}
        for g in range(1, n_groups + 1):
            start = int((g - 1) * n / n_groups)
            end = int(g * n / n_groups)
            groups[g] = sorted_syms[start:end]
        return groups

    def _empty_result(self, factor_name: str, n_groups: int) -> QuintileResult:
        empty_groups = [
            GroupStats(
                group=g,
                annualized_return=0.0,
                sharpe_ratio=0.0,
                max_drawdown=0.0,
                nav_series=[{"date": "N/A", "nav": 1.0}],
            )
            for g in range(1, n_groups + 1)
        ]
        return QuintileResult(
            factor_name=factor_name,
            n_groups=n_groups,
            groups=empty_groups,
            spread_return=0.0,
            long_short_sharpe=0.0,
            monotonicity_score=0.0,
            verdict="invalid",
        )
