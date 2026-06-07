"""Factor mining: evaluate Qlib DSL expressions via IC/ICIR metrics.

QuantAlpha flow: LLM proposes expression → this module computes IC →
good factors saved to FactorLibrary → periodic full backtest via pipeline.run()

The IC evaluation uses the TRAIN+VALID period only (never test period).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_QLIB_DATA_DIR = Path("~/.qlib/qlib_data/cn_data").expanduser()

# ── Market regime periods (based on CSI300 annual performance) ─────────────
# Bull: CSI300 clearly up; Bear: CSI300 clearly down
_BULL_PERIODS = [
    ("2019-01-01", "2021-12-31"),   # 3-year post-trade-war recovery + liquidity bull
    ("2024-01-01", "2024-12-31"),   # 2024 policy-driven bull (+16.2%)
]
_BEAR_PERIODS = [
    ("2018-01-01", "2018-12-31"),   # trade war bear
    ("2022-01-01", "2022-12-31"),   # rate hike / property crisis bear
    ("2023-01-01", "2023-12-31"),   # deflation / weak recovery bear (-11.7%)
]


def evaluate_factors(
    expressions: list[str],
    instruments: list[str],
    train_start: str,
    valid_end: str,
    label_expr: str = "Ref($close,-2)/Ref($close,-1)-1",
    qlib_dir: Path = _QLIB_DATA_DIR,
    min_cross_section_size: int = 20,
) -> list[dict[str, Any]]:
    """Compute cross-sectional IC metrics for a list of Qlib DSL expressions.

    Uses the period train_start ~ valid_end for evaluation (never touches test period).
    Requires Qlib data to already be written to qlib_dir (run pipeline.run() first).

    Args:
        expressions:     List of Qlib DSL strings, e.g. ["Ref($close,-5)/Ref($close,-1)-1"]
        instruments:     List of Qlib symbols, e.g. ["SH600519", "SZ000001"]
        train_start:     Start date for IC calculation
        valid_end:       End date for IC calculation (must NOT include test period)
        label_expr:      Forward return expression (the prediction target)
        qlib_dir:        Path to Qlib binary data directory
        min_cross_section_size: Minimum number of stocks in a cross-section for that
                         date's IC to count. Avoids IC from sparse cross-sections.

    Returns:
        List of dicts, one per expression:
        {
            "expression": str,
            "ic":         float,   # Pearson correlation (mean over dates)
            "icir":       float,   # IC / std(IC)
            "rank_ic":    float,   # Spearman rank correlation (mean over dates)
            "rank_icir":  float,   # RankIC / std(RankIC)
            "n_days":     int,     # Number of valid dates used
            "error":      str | None,  # Error message if evaluation failed
        }
    """
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    # Init Qlib (idempotent)
    try:
        qlib.init(provider_uri=str(qlib_dir), region=REG_CN)
    except Exception:
        pass  # already initialized

    results = []
    for expr in expressions:
        result: dict[str, Any] = {
            "expression": expr,
            "ic": 0.0, "icir": 0.0,
            "rank_ic": 0.0, "rank_icir": 0.0,
            "n_days": 0, "error": None,
        }
        try:
            result = _compute_ic(
                expr, instruments, train_start, valid_end,
                label_expr, min_cross_section_size, D,
            )
            result["expression"] = expr
        except Exception as exc:
            result["error"] = str(exc)
            logger.warning("IC evaluation failed for '%s': %s", expr[:60], exc)
        results.append(result)

    return results


_MIN_IC_DATES = 20   # CB-3: require at least 20 cross-sections before computing ICIR


def _compute_ic(
    expression: str,
    instruments: list[str],
    start_time: str,
    end_time: str,
    label_expr: str,
    min_cross_section_size: int,
    D: Any,
    return_daily: bool = False,
) -> dict[str, Any]:
    """Compute cross-sectional IC for a single expression.

    If return_daily=True, includes 'daily_rank_ics' (list[float]) for caller
    aggregation — used by _ic_for_periods to avoid inflating ICIR.
    """
    from scipy.stats import spearmanr  # type: ignore[import]

    feature_df = D.features(
        instruments,
        [expression, label_expr],
        start_time=start_time,
        end_time=end_time,
        freq="day",
    )
    if feature_df is None or feature_df.empty:
        return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0,
                "n_days": 0, "error": "empty data", "daily_rank_ics": []}

    # II-1: guard column count before rename
    if feature_df.shape[1] != 2:
        raise ValueError(
            f"D.features returned {feature_df.shape[1]} columns, expected 2. "
            f"Expression may be invalid: {expression[:80]}"
        )
    feature_df.columns = ["factor", "label"]
    feature_df = feature_df.dropna()

    ics: list[float] = []
    rank_ics: list[float] = []

    for _date, group in feature_df.groupby(level="datetime"):
        if len(group) < min_cross_section_size:
            continue
        f = group["factor"].values.astype(float)
        r = group["label"].values.astype(float)

        mask = np.isfinite(f) & np.isfinite(r)
        f, r = f[mask], r[mask]
        if len(f) < min_cross_section_size:
            continue

        corr_mat = np.corrcoef(f, r)
        ic = float(corr_mat[0, 1])
        if not np.isnan(ic):
            ics.append(ic)

        rho, _ = spearmanr(f, r)
        if not np.isnan(rho):
            rank_ics.append(float(rho))

    if len(ics) < _MIN_IC_DATES:
        return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0,
                "n_days": len(ics),
                "error": f"too few valid dates ({len(ics)} < {_MIN_IC_DATES})",
                "daily_rank_ics": rank_ics}

    ic_mean = float(np.mean(ics))
    ic_std   = float(np.std(ics,      ddof=1))
    ric_mean = float(np.mean(rank_ics)) if rank_ics else 0.0
    ric_std  = float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else 1.0

    result = {
        "ic":        round(ic_mean,  6),
        "icir":      round(ic_mean  / (ic_std  + 1e-10), 4),
        "rank_ic":   round(ric_mean, 6),
        "rank_icir": round(ric_mean / (ric_std + 1e-10), 4),
        "n_days":    len(ics),
        "error":     None,
    }
    if return_daily:
        result["daily_rank_ics"] = rank_ics
    return result


def evaluate_factors_cross_regime(
    expressions: list[str],
    instruments: list[str],
    label_expr: str = "Ref($close,-2)/Ref($close,-1)-1",
    qlib_dir: Path = _QLIB_DATA_DIR,
    min_regime_rank_icir: float = 0.05,
    min_cross_section_size: int = 20,
) -> list[dict[str, Any]]:
    """Evaluate factors with cross-regime stability: IC must be consistent in
    BOTH bull and bear market periods to be considered regime-robust.

    A factor is 'cross_regime_stable' if:
    1. |RankICIR| >= min_regime_rank_icir in bull periods
    2. |RankICIR| >= min_regime_rank_icir in bear periods
    3. Same IC sign in both regimes (consistently contrarian OR consistently momentum)

    This filters out factors that only work in one market regime.

    Returns list of dicts with all standard IC fields plus:
        bull_rank_ic, bull_rank_icir, bull_n_days
        bear_rank_ic, bear_rank_icir, bear_n_days
        cross_regime_stable (bool)
        regime_consistency (str): "contrarian" | "momentum" | "unstable"
    """
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    try:
        qlib.init(provider_uri=str(qlib_dir), region=REG_CN)
    except Exception:
        pass

    def _ic_for_periods(periods: list[tuple[str, str]], expr: str) -> dict[str, Any]:
        """Aggregate IC over a list of (start, end) sub-periods.

        Collects actual daily rank-ICs from each sub-period so that ICIR is
        computed from the full daily distribution, not from replicated period means.
        """
        all_daily_rank_ics: list[float] = []

        for start, end in periods:
            try:
                sub = _compute_ic(
                    expr, instruments, start, end,
                    label_expr, min_cross_section_size, D,
                    return_daily=True,
                )
                if sub.get("error") or sub["n_days"] < 10:
                    continue
                all_daily_rank_ics.extend(sub.get("daily_rank_ics", []))
            except Exception:
                continue

        if len(all_daily_rank_ics) < _MIN_IC_DATES:
            return {"rank_ic": 0.0, "rank_icir": 0.0, "n_days": len(all_daily_rank_ics)}

        ric_mean = float(np.mean(all_daily_rank_ics))
        ric_std  = float(np.std(all_daily_rank_ics, ddof=1)) if len(all_daily_rank_ics) > 1 else 1.0
        return {
            "rank_ic":    round(ric_mean, 6),
            "rank_icir":  round(ric_mean / (ric_std + 1e-10), 4),
            "n_days":     len(all_daily_rank_ics),
        }

    results = []
    for expr in expressions:
        try:
            # Full period IC (baseline)
            full = _compute_ic(
                expr, instruments,
                min(_p[0] for _p in _BULL_PERIODS + _BEAR_PERIODS),
                max(_p[1] for _p in _BULL_PERIODS + _BEAR_PERIODS),
                label_expr, min_cross_section_size, D,
            )
            full["expression"] = expr

            # Regime-split IC
            bull = _ic_for_periods(_BULL_PERIODS, expr)
            bear = _ic_for_periods(_BEAR_PERIODS, expr)

            # Cross-regime stability check
            bull_ok = abs(bull["rank_icir"]) >= min_regime_rank_icir and bull["n_days"] >= _MIN_IC_DATES
            bear_ok = abs(bear["rank_icir"]) >= min_regime_rank_icir and bear["n_days"] >= _MIN_IC_DATES
            same_sign = (bull["rank_ic"] * bear["rank_ic"]) > 0  # both + or both -

            cross_regime_stable = bull_ok and bear_ok and same_sign

            if not cross_regime_stable:
                consistency = "unstable"
            elif bull["rank_ic"] < 0 and bear["rank_ic"] < 0:
                consistency = "contrarian"   # consistent negative IC
            else:
                consistency = "momentum"     # consistent positive IC

            result = {
                **full,
                "bull_rank_ic":    bull["rank_ic"],
                "bull_rank_icir":  bull["rank_icir"],
                "bull_n_days":     bull["n_days"],
                "bear_rank_ic":    bear["rank_ic"],
                "bear_rank_icir":  bear["rank_icir"],
                "bear_n_days":     bear["n_days"],
                "cross_regime_stable": cross_regime_stable,
                "regime_consistency":  consistency,
            }
        except Exception as exc:
            result = {
                "expression": expr, "error": str(exc),
                "rank_ic": 0.0, "rank_icir": 0.0,
                "bull_rank_icir": 0.0, "bear_rank_icir": 0.0,
                "cross_regime_stable": False, "regime_consistency": "unstable",
            }
        results.append(result)
    return results
