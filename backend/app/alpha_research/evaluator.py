"""Factor evaluator: compute IC, RankIC, and backtest metrics.

Evaluation pipeline (no Qlib dependency):
  1. Execute factor code on historical OHLCV bars
  2. Compute cross-sectional IC/RankIC against forward N-day returns
  3. Aggregate into BacktestMetrics

Primary metric is RankIC (Spearman rank correlation), consistent with
QuantaAlpha's choice: it is more robust to outliers than Pearson IC.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr  # type: ignore[import]

from app.alpha_research.trajectory import BacktestMetrics, FactorSpec

logger = logging.getLogger(__name__)


class FactorEvaluator:
    """Evaluate FactorSpec objects against historical bar data."""

    def __init__(self, forward_days: int = 5) -> None:
        self.forward_days = forward_days

    def evaluate(
        self,
        spec: FactorSpec,
        bars_dict: dict[str, pd.DataFrame],  # symbol -> OHLCV DataFrame
        min_stocks: int = 20,
    ) -> BacktestMetrics:
        """Run full evaluation for a single factor across a universe.

        Args:
            spec: Factor to evaluate.
            bars_dict: Historical bars for each symbol.
            min_stocks: Minimum stocks per date for a valid IC observation.

        Returns:
            BacktestMetrics with IC, RankIC, ICIR, etc.
        """
        # 1. Compute factor values for each symbol
        factor_values: dict[str, pd.Series] = {}
        for sym, bars in bars_dict.items():
            if bars.empty or len(bars) < 30:
                continue
            try:
                val = self._compute_factor(spec.code, bars)
                if val is not None and not val.empty:
                    factor_values[sym] = val
            except Exception as exc:
                logger.debug("Factor %s failed on %s: %s", spec.name, sym, exc)

        if not factor_values:
            return BacktestMetrics()

        # 2. Build cross-sectional panel: date → {symbol: factor_value}
        # 3. Build forward return panel: date → {symbol: N-day fwd return}
        all_dates = sorted({
            str(d) for s in factor_values.values()
            for d in s.index.astype(str)
        })

        ic_series: list[float] = []
        rank_ic_series: list[float] = []

        for date_str in all_dates:
            fvals: list[float] = []
            frets: list[float] = []

            for sym, fseries in factor_values.items():
                bars = bars_dict.get(sym)
                if bars is None:
                    continue
                dates = bars["date"].astype(str).values if "date" in bars.columns else bars.index.astype(str)
                idx = np.where(dates == date_str)[0]
                if len(idx) == 0:
                    continue
                i = idx[0]
                if i + self.forward_days >= len(bars):
                    continue

                # Factor value at date
                try:
                    fval = float(fseries.iloc[i])
                    if np.isnan(fval) or np.isinf(fval):
                        continue
                except (IndexError, ValueError):
                    continue

                # Forward return (T+1 to T+forward_days, avoiding lookahead)
                fwd_ret = float(
                    bars.iloc[i + self.forward_days]["close"] / bars.iloc[i]["close"] - 1
                )
                fvals.append(fval)
                frets.append(fwd_ret)

            if len(fvals) < min_stocks:
                continue

            f_arr = np.array(fvals)
            r_arr = np.array(frets)

            # Pearson IC
            try:
                ic = float(np.corrcoef(f_arr, r_arr)[0, 1])
                if not np.isnan(ic):
                    ic_series.append(ic)
            except Exception:
                pass

            # Spearman RankIC
            try:
                rank_ic, _ = spearmanr(f_arr, r_arr)
                if not np.isnan(rank_ic):
                    rank_ic_series.append(float(rank_ic))
            except Exception:
                pass

        if not rank_ic_series:
            return BacktestMetrics()

        ic_arr      = np.array(ic_series) if ic_series else np.array([0.0])
        rank_ic_arr = np.array(rank_ic_series)

        ic_mean     = float(np.mean(ic_arr))
        rank_ic_mean = float(np.mean(rank_ic_arr))
        ic_std      = float(np.std(ic_arr)) if len(ic_arr) > 1 else 1e-6
        rank_std    = float(np.std(rank_ic_arr)) if len(rank_ic_arr) > 1 else 1e-6

        # ICIR = IC_mean / IC_std (annualised assuming ~252/forward_days observations)
        ic_ir      = ic_mean / ic_std if ic_std > 1e-6 else 0.0
        rank_ic_ir = rank_ic_mean / rank_std if rank_std > 1e-6 else 0.0

        # Win rate: fraction of dates with IC > 0
        ic_win_rate = float(np.mean(rank_ic_arr > 0))

        # Approximate long-short return: long top quintile, short bottom quintile
        ann_ret, max_dd, sharpe = self._long_short_return(
            factor_values, bars_dict, all_dates
        )

        return BacktestMetrics(
            ic               = round(ic_mean, 6),
            rank_ic          = round(rank_ic_mean, 6),
            ic_ir            = round(ic_ir, 4),
            rank_ic_ir       = round(rank_ic_ir, 4),
            ic_win_rate      = round(ic_win_rate, 4),
            annualized_return= round(ann_ret, 4),
            max_drawdown     = round(max_dd, 4),
            sharpe           = round(sharpe, 4),
            n_dates          = len(rank_ic_series),
        )

    # ── Helpers ──────────────────────────────────────────────────────────

    def _compute_factor(self, code: str, bars: pd.DataFrame) -> pd.Series | None:
        """Execute factor code and return the resulting Series."""
        ns: dict[str, Any] = {"pd": pd, "np": np}
        exec(code, ns)  # noqa: S102
        fn = ns.get("compute")
        if fn is None:
            return None
        result = fn(bars)
        if isinstance(result, pd.Series):
            result.index = range(len(result))
        return result

    def _long_short_return(
        self,
        factor_values: dict[str, pd.Series],
        bars_dict: dict[str, pd.DataFrame],
        all_dates: list[str],
        rebalance_every: int = 5,
    ) -> tuple[float, float, float]:
        """Compute approximate long-short (top 20% - bottom 20%) daily returns."""
        daily_ls: list[float] = []

        for idx_d, date_str in enumerate(all_dates[:-self.forward_days]):
            if idx_d % rebalance_every != 0:
                daily_ls.append(0.0)
                continue

            scores: dict[str, float] = {}
            fwd_rets: dict[str, float] = {}

            for sym, fseries in factor_values.items():
                bars = bars_dict.get(sym)
                if bars is None:
                    continue
                dates = bars["date"].astype(str).values if "date" in bars.columns else bars.index.astype(str)
                loc = np.where(dates == date_str)[0]
                if len(loc) == 0 or loc[0] + self.forward_days >= len(bars):
                    continue
                i = loc[0]
                try:
                    fval = float(fseries.iloc[i])
                    if np.isnan(fval) or np.isinf(fval):
                        continue
                    fwd = float(bars.iloc[i + self.forward_days]["close"] / bars.iloc[i]["close"] - 1)
                    scores[sym] = fval
                    fwd_rets[sym] = fwd
                except Exception:
                    continue

            if len(scores) < 10:
                daily_ls.append(0.0)
                continue

            syms = sorted(scores, key=lambda s: scores[s])
            q = max(1, len(syms) // 5)
            bottom = syms[:q]
            top    = syms[-q:]
            ls_ret = (
                np.mean([fwd_rets[s] for s in top]) -
                np.mean([fwd_rets[s] for s in bottom])
            )
            daily_ls.append(float(ls_ret))

        if not daily_ls:
            return 0.0, 0.0, 0.0

        arr = np.array(daily_ls)
        # Scale to daily (rebalance_every days per observation)
        ann   = float(np.mean(arr) * 252)
        vol   = float(np.std(arr) * np.sqrt(252))
        sharpe = ann / vol if vol > 1e-6 else 0.0

        # Max drawdown on cumulative LS NAV
        cumret = np.cumprod(1 + arr)
        peak   = np.maximum.accumulate(cumret)
        dd     = (cumret - peak) / peak
        max_dd = float(dd.min())

        return ann, max_dd, sharpe
