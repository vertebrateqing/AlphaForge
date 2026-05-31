"""IC (Information Coefficient) analyzer for factor validation."""

from __future__ import annotations

import logging
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats  # type: ignore[import]

from app.schemas.validation import ICReport

logger = logging.getLogger(__name__)


def _get_verdict(
    ic_mean: float,
    icir: float,
    pos_ratio: float,
    p_value: float,
) -> Literal["strong", "moderate", "weak", "invalid"]:
    """Determine IC verdict from summary statistics.

    Thresholds (from SPEC):
      strong:   |ic_mean|>0.05 AND icir>0.5 AND pos_ratio>0.6 AND p<0.01
      moderate: |ic_mean|>0.03 AND icir>0.3 AND pos_ratio>0.55 AND p<0.05
      weak:     |ic_mean|>0.01
      invalid:  otherwise
    """
    abs_ic = abs(ic_mean)
    if abs_ic > 0.05 and icir > 0.5 and pos_ratio > 0.6 and p_value < 0.01:
        return "strong"
    if abs_ic > 0.03 and icir > 0.3 and pos_ratio > 0.55 and p_value < 0.05:
        return "moderate"
    if abs_ic > 0.01:
        return "weak"
    return "invalid"


class ICAnalyzer:
    """Compute cross-sectional IC time series and summary statistics."""

    def compute(
        self,
        factor_name: str,
        factor_series: pd.DataFrame,
        return_series: pd.DataFrame,
        method: Literal["pearson", "spearman"] = "spearman",
    ) -> ICReport:
        """Compute IC report for a factor.

        Args:
            factor_name: Identifier for the factor.
            factor_series: DataFrame indexed by date, columns = symbols.
            return_series: DataFrame indexed by date, columns = symbols, values = forward returns.
            method: Correlation method.

        Returns:
            ICReport with full statistics.
        """
        # Align on common dates and symbols
        common_dates = factor_series.index.intersection(return_series.index)
        common_cols = factor_series.columns.intersection(return_series.columns)

        if common_dates.empty or common_cols.empty:
            return self._empty_report(factor_name, method)

        f = factor_series.loc[common_dates, common_cols]
        r = return_series.loc[common_dates, common_cols]

        ic_records: list[dict[str, object]] = []

        for date in common_dates:
            f_row = f.loc[date].dropna()
            r_row = r.loc[date].dropna()
            common_syms = f_row.index.intersection(r_row.index)
            if len(common_syms) < 10:
                continue

            x = f_row[common_syms].values.astype(float)
            y = r_row[common_syms].values.astype(float)

            try:
                if method == "spearman":
                    corr, _ = stats.spearmanr(x, y)
                else:
                    corr, _ = stats.pearsonr(x, y)

                if math.isnan(corr):
                    continue
                ic_records.append({"date": str(date), "ic": float(corr)})
            except Exception as exc:
                logger.debug("IC computation skipped for date %s: %s", date, exc)

        if not ic_records:
            return self._empty_report(factor_name, method)

        ic_values = np.array([rec["ic"] for rec in ic_records], dtype=float)
        n = len(ic_values)
        ic_mean = float(np.mean(ic_values))
        ic_std = float(np.std(ic_values, ddof=1)) if n > 1 else 0.0
        icir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
        positive_ratio = float(np.sum(ic_values > 0) / n)

        # t-test
        if ic_std > 1e-10 and n > 1:
            t_stat = ic_mean / (ic_std / math.sqrt(n))
            p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
        else:
            t_stat = 0.0
            p_value = 1.0

        verdict = _get_verdict(ic_mean, icir, positive_ratio, p_value)

        return ICReport(
            factor_name=factor_name,
            method=method,
            ic_series=ic_records,
            ic_mean=ic_mean,
            ic_std=ic_std,
            icir=icir,
            positive_ratio=positive_ratio,
            t_stat=t_stat,
            p_value=p_value,
            verdict=verdict,
        )

    def _empty_report(
        self, factor_name: str, method: str
    ) -> ICReport:
        return ICReport(
            factor_name=factor_name,
            method=method,
            ic_series=[],
            ic_mean=0.0,
            ic_std=0.0,
            icir=0.0,
            positive_ratio=0.0,
            t_stat=0.0,
            p_value=1.0,
            verdict="invalid",
        )
