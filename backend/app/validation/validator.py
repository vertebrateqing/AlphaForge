"""FactorValidator: orchestrates IC, quintile, and benchmark validation."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.schemas.validation import (
    BenchmarkReport,
    ICReport,
    QuintileResult,
    ValidationReport,
)
from app.validation.benchmark import BenchmarkComparator
from app.validation.ic_analyzer import ICAnalyzer
from app.validation.quintile_backtest import QuintileBacktester

logger = logging.getLogger(__name__)

VALIDATION_COLLECTION = "validation_reports"

_VERDICT_RANK: dict[str, int] = {
    "strong": 3,
    "moderate": 2,
    "weak": 1,
    "invalid": 0,
}


def _min_verdict(
    *verdicts: Literal["strong", "moderate", "weak", "invalid"],
) -> Literal["strong", "moderate", "weak", "invalid"]:
    """Return the weakest (minimum severity) verdict."""
    rank = min(_VERDICT_RANK.get(v, 0) for v in verdicts)
    for label, r in _VERDICT_RANK.items():
        if r == rank:
            return label  # type: ignore[return-value]
    return "invalid"


class FactorValidator:
    """Orchestrate all three validation methods for a factor or ML model."""

    def __init__(
        self,
        factor_store: Any,
        model_trainer: Any,
        data_service: Any,
        db: Any = None,
    ) -> None:
        self._factor_store = factor_store
        self._model_trainer = model_trainer
        self._data_service = data_service
        self._db = db

        self._ic_analyzer = ICAnalyzer()
        self._quintile_bt = QuintileBacktester()
        self._benchmark_cmp = BenchmarkComparator()

    async def validate(
        self,
        factor_name: str | None,
        experiment_id: str | None,
        universe: list[str],
        start_date: str,
        end_date: str,
        forward_days: int = 5,
    ) -> ValidationReport:
        """Run full validation and return a combined ValidationReport.

        Args:
            factor_name: Factor name (factor mode).
            experiment_id: ML experiment ID (ML mode).
            universe: List of stock symbols.
            start_date: Start date YYYY-MM-DD.
            end_date: End date YYYY-MM-DD.
            forward_days: Forward return horizon for IC computation.

        Returns:
            ValidationReport persisted to MongoDB.
        """
        report_id = str(uuid.uuid4())

        # 1. Fetch bars for all symbols
        bars: dict[str, pd.DataFrame] = {}
        for sym in universe:
            try:
                bar_list = await self._data_service.get_bars(sym, start_date, end_date)
                if bar_list:
                    bars[sym] = pd.DataFrame([b.model_dump() for b in bar_list])
            except Exception as exc:
                logger.warning("Could not fetch bars for %s: %s", sym, exc)

        # 2. Build factor DataFrame (date × symbol)
        factor_df = self._build_factor_df(factor_name, experiment_id, bars)

        # 3. Build 1-day and forward N-day return DataFrames
        return_1d_df, return_fwd_df = self._build_return_dfs(bars, forward_days)

        # 4. IC analysis (using forward N-day returns)
        ic_report = self._ic_analyzer.compute(
            factor_name or (experiment_id or "unknown"),
            factor_df,
            return_fwd_df,
        )

        # 5. Quintile backtest (using 1-day returns)
        quintile_result = self._quintile_bt.run(
            factor_name or (experiment_id or "unknown"),
            factor_df,
            return_1d_df,
        )

        # 6. Benchmark comparison: top-group strategy vs equal-weight benchmark
        benchmark_rets, strategy_rets = self._build_strategy_and_benchmark(
            factor_df, return_1d_df
        )
        benchmark_report = self._benchmark_cmp.compare(strategy_rets, benchmark_rets)

        # 7. Overall verdict
        overall = _min_verdict(
            ic_report.verdict,
            quintile_result.verdict,
            benchmark_report.verdict,
        )

        report = ValidationReport(
            report_id=report_id,
            factor_name=factor_name,
            experiment_id=experiment_id,
            universe=universe,
            start_date=start_date,
            end_date=end_date,
            forward_days=forward_days,
            ic_report=ic_report,
            quintile_result=quintile_result,
            benchmark_report=benchmark_report,
            overall_verdict=overall,
            created_at=datetime.utcnow(),
        )

        # 8. Persist to MongoDB (graceful degradation)
        await self._persist(report)

        return report

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_factor_df(
        self,
        factor_name: str | None,
        experiment_id: str | None,
        bars: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Build date × symbol factor DataFrame."""
        result: dict[str, pd.Series] = {}
        for sym, df in bars.items():
            if df.empty or "date" not in df.columns:
                continue
            try:
                if factor_name:
                    series = self._factor_store.compute(factor_name, df)
                    dates = df["date"].astype(str).values
                    s = pd.Series(series.values, index=dates, name=sym)
                    result[sym] = s
                # ML mode: skip for now (would require async predict)
            except Exception as exc:
                logger.warning("Factor build failed for %s: %s", sym, exc)

        if not result:
            return pd.DataFrame()

        return pd.DataFrame(result)

    def _build_return_dfs(
        self,
        bars: dict[str, pd.DataFrame],
        forward_days: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build 1-day and forward N-day return DataFrames."""
        returns_1d: dict[str, pd.Series] = {}
        returns_fwd: dict[str, pd.Series] = {}

        for sym, df in bars.items():
            if df.empty or "close" not in df.columns or "date" not in df.columns:
                continue
            closes = df["close"].astype(float).reset_index(drop=True)
            dates = df["date"].astype(str).reset_index(drop=True)

            r1 = closes.pct_change()
            r_fwd = closes.shift(-forward_days) / closes - 1.0

            returns_1d[sym] = pd.Series(r1.values, index=dates, name=sym)
            returns_fwd[sym] = pd.Series(r_fwd.values, index=dates, name=sym)

        r1_df = pd.DataFrame(returns_1d).dropna(how="all")
        rfwd_df = pd.DataFrame(returns_fwd).dropna(how="all")
        return r1_df, rfwd_df

    def _build_strategy_and_benchmark(
        self,
        factor_df: pd.DataFrame,
        return_1d_df: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        """Build benchmark (equal-weight) and strategy (top-quintile) returns."""
        if factor_df.empty or return_1d_df.empty:
            empty = pd.Series(dtype=float)
            return empty, empty

        common_dates = factor_df.index.intersection(return_1d_df.index)
        if len(common_dates) < 2:
            empty = pd.Series(dtype=float)
            return empty, empty

        benchmark_rets: list[float] = []
        strategy_rets: list[float] = []
        dates_list: list[str] = []

        for date in common_dates:
            ret_row = return_1d_df.loc[date].dropna()
            if ret_row.empty:
                continue

            # Benchmark: equal weight all symbols
            bm_ret = float(ret_row.mean())
            benchmark_rets.append(bm_ret)
            dates_list.append(str(date))

            # Strategy: top quintile by factor score
            if date in factor_df.index:
                score_row = factor_df.loc[date].dropna()
                common_syms = score_row.index.intersection(ret_row.index)
                if len(common_syms) >= 2:
                    top_n = max(1, len(common_syms) // 5)
                    top_syms = score_row[common_syms].nlargest(top_n).index
                    strat_ret = float(ret_row[top_syms].mean())
                else:
                    strat_ret = bm_ret
            else:
                strat_ret = bm_ret
            strategy_rets.append(strat_ret)

        idx = pd.Index(dates_list)
        return (
            pd.Series(benchmark_rets, index=idx),
            pd.Series(strategy_rets, index=idx),
        )

    async def _persist(self, report: ValidationReport) -> None:
        """Persist report to MongoDB (graceful degradation)."""
        if self._db is None:
            return
        try:
            doc = report.model_dump()
            doc["created_at"] = doc["created_at"].isoformat() if isinstance(
                doc.get("created_at"), datetime
            ) else doc.get("created_at")
            await self._db[VALIDATION_COLLECTION].insert_one(doc)
        except Exception as exc:
            logger.warning("Failed to persist validation report %s: %s", report.report_id, exc)
