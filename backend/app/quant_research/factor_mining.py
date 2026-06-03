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
    min_cross_section_size: int,  # II-2: renamed from min_valid_days (this is a stock count)
    D: Any,
) -> dict[str, Any]:
    """Compute cross-sectional IC for a single expression."""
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
                "n_days": 0, "error": "empty data"}

    # II-1: guard column count before rename (invalid expression may return != 2 cols)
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

    # CB-3: require minimum date count before computing ICIR to prevent
    # std=0 (single sample) from producing ICIR in the billions.
    if len(ics) < _MIN_IC_DATES:
        return {"ic": 0.0, "icir": 0.0, "rank_ic": 0.0, "rank_icir": 0.0,
                "n_days": len(ics),
                "error": f"too few valid dates ({len(ics)} < {_MIN_IC_DATES})"}

    ic_mean = float(np.mean(ics))
    # MI-4: use sample std (ddof=1) — matches standard ICIR formula
    ic_std   = float(np.std(ics,      ddof=1))
    ric_mean = float(np.mean(rank_ics)) if rank_ics else 0.0
    ric_std  = float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else 1.0

    return {
        "ic":        round(ic_mean,  6),
        "icir":      round(ic_mean  / (ic_std  + 1e-10), 4),
        "rank_ic":   round(ric_mean, 6),
        "rank_icir": round(ric_mean / (ric_std + 1e-10), 4),
        "n_days":    len(ics),
        "error":     None,
    }
