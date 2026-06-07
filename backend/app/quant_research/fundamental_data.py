"""Fundamental data loader for AlphaForge.

Provides FundamentalDataLoader which fetches EP, BP, DP, ROE_trend and
OCF_quality features from AkShare, caches them as Parquet files, applies
Point-in-Time (PIT) conservative lag for quarterly features, forward-fills
to daily frequency, and returns a cross-section rank-normalised MultiIndex
DataFrame compatible with Qlib's (datetime, instrument) index format.

Design notes
------------
- Daily valuation features (EP, BP, DP) come from ``stock_zh_valuation_baidu``.
  The Baidu endpoint returns a ``date / value`` table for a single stock and
  indicator; we loop over codes and cache each (code, indicator) pair.
- Quarterly fundamental features (ROE_trend, OCF_quality) come from
  ``stock_financial_analysis_indicator`` (Sina Finance).  The raw data is
  quarterly (report dates: 03-31, 06-30, 09-30, 12-31).  PIT lag is applied
  before forward-filling to daily frequency.
- All features are renamed with the ``fund_`` prefix to avoid collisions with
  Alpha158 column names.
- Cross-section rank normalisation (rank / n) is applied per trading date so
  each feature lies in (0, 1] and is scale-invariant.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

# Baidu indicator strings for daily valuation
# Note: DP (dividend yield) is NOT supported — AkShare's Baidu endpoint only provides
# PE/PB/PS/market_cap, no dividend yield.  Use stock_a_lg_indicator (eastmoney) if
# true DP is needed.  DP has been removed from SUPPORTED_FEATURES to prevent silent
# creation of a duplicate EP feature.
_BAIDU_INDICATORS: dict[str, str] = {
    "EP": "市盈率(TTM)",   # EP = 1/PE_TTM
    "BP": "市净率",         # BP = 1/PB
}

# Mapping from feature name to column in stock_financial_analysis_indicator
_SINA_COLUMNS: dict[str, str] = {
    "ROE":         "净资产收益率(%)",
    "OCF_NI_RATIO": "经营现金净流量与净利润的比率(%)",
}

# PIT lag: report_month → earliest_use_month (1-indexed)
# (quarter_end_month, earliest_available_month_offset)
_PIT_LAG: dict[int, int] = {
    3:  5,   # Q1 (Mar 31)  → available May 1
    6:  9,   # Q2 (Jun 30)  → available Sep 1
    9:  11,  # Q3 (Sep 30)  → available Nov 1
    12: 5,   # Q4 (Dec 31)  → available May 1 of NEXT year
}

# AkShare retry settings
_MAX_RETRIES = 3
_RETRY_DELAY = 2.0   # seconds

# Cache TTL: 7 days
_CACHE_TTL_DAYS = 7


# ── Helper: AkShare with retry ────────────────────────────────────────────────

def _ak_call_with_retry(fn, *args, **kwargs) -> pd.DataFrame | None:
    """Call an AkShare function with exponential-backoff retry."""
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            result = fn(*args, **kwargs)
            if result is not None and not result.empty:
                return result
            return result
        except Exception as exc:
            if attempt == _MAX_RETRIES:
                logger.warning("AkShare call %s failed after %d attempts: %s",
                               fn.__name__, _MAX_RETRIES, exc)
                return None
            wait = _RETRY_DELAY * (2 ** (attempt - 1))
            logger.debug("AkShare %s attempt %d/%d failed (%s); retrying in %.1fs",
                         fn.__name__, attempt, _MAX_RETRIES, exc, wait)
            time.sleep(wait)
    return None


# ── Symbol helpers ────────────────────────────────────────────────────────────

def _to_qlib_sym(code: str) -> str:
    """Convert 6-digit A-share code to Qlib CN symbol (SH/SZ prefix)."""
    code = code.strip().upper()
    if code.startswith(("SH", "SZ")):
        return code
    return f"SH{code}" if code.startswith(("6", "9")) else f"SZ{code}"


# ── PIT lag application ───────────────────────────────────────────────────────

def _apply_pit_lag(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Shift quarterly report dates forward to the earliest available date.

    Rules (conservative):
      Q1  (Mar 31)  → May 1
      Q2  (Jun 30)  → Sep 1
      Q3  (Sep 30)  → Nov 1
      Q4  (Dec 31)  → May 1 of following year

    The ``date_col`` column is modified in-place (a copy is returned).
    """
    df = df.copy()
    new_dates: list[date] = []
    for d in df[date_col]:
        if isinstance(d, pd.Timestamp):
            d = d.date()
        month = d.month
        if month == 12:
            # Year-end report: available May 1 of NEXT year
            new_dates.append(date(d.year + 1, 5, 1))
        else:
            avail_month = _PIT_LAG.get(month, month + 2)
            new_dates.append(date(d.year, avail_month, 1))
    df[date_col] = new_dates
    return df


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _cache_path(cache_dir: Path, code: str, feature_type: str) -> Path:
    return cache_dir / f"{code}_{feature_type}.parquet"


def _is_cache_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    mtime = path.stat().st_mtime
    age_days = (time.time() - mtime) / 86400
    return age_days < _CACHE_TTL_DAYS


def _read_cache(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_parquet(path)
    except Exception as exc:
        logger.debug("Cache read failed (%s): %s", path, exc)
        return None


def _write_cache(path: Path, df: pd.DataFrame) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    except Exception as exc:
        logger.warning("Cache write failed (%s): %s", path, exc)


# ── Daily valuation data (EP, BP, DP) ────────────────────────────────────────

def _fetch_daily_valuation(code: str, indicator_key: str) -> pd.DataFrame | None:
    """Fetch daily valuation series for one stock from Baidu.

    Returns DataFrame with columns [date, value] where date is datetime64.
    """
    import akshare as ak

    baidu_indicator = _BAIDU_INDICATORS[indicator_key]
    raw = _ak_call_with_retry(
        ak.stock_zh_valuation_baidu,
        symbol=code,
        indicator=baidu_indicator,
        period="全部",
    )
    if raw is None or raw.empty:
        return None

    df = raw.rename(columns={"date": "date", "value": "value"})[["date", "value"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["value"])
    df = df[df["value"] > 0]   # PE/PB must be positive
    df = df.sort_values("date").reset_index(drop=True)
    return df


def _compute_daily_feature(
    code: str,
    feature: str,
    cache_dir: Path,
    start: str,
    end: str,
) -> pd.Series | None:
    """Return a daily Series (index=date) for a valuation feature.

    EP = 1 / PE_TTM
    BP = 1 / PB
    DP = EP (proxy; true dividend yield requires separate per-stock data)
    """
    cache_key = f"valuation_{feature}"
    cpath = _cache_path(cache_dir, code, cache_key)

    if _is_cache_fresh(cpath):
        cached = _read_cache(cpath)
        if cached is not None and not cached.empty:
            s = cached["value"]
            s.index = pd.to_datetime(cached["date"])
            return s.loc[start:end] if len(s) > 0 else None

    raw = _fetch_daily_valuation(code, feature)
    if raw is None or raw.empty:
        return None

    # Invert: EP = 1/PE, BP = 1/PB
    raw["value"] = 1.0 / raw["value"]
    raw.loc[~np.isfinite(raw["value"]), "value"] = np.nan

    # Persist full history
    _write_cache(cpath, raw)

    s = raw.set_index("date")["value"]
    return s.loc[start:end] if len(s) > 0 else None


# ── Quarterly fundamental data (ROE_trend, OCF_quality) ──────────────────────

def _fetch_quarterly_fundamental(code: str) -> pd.DataFrame | None:
    """Fetch quarterly fundamental indicators from Sina Finance.

    Returns DataFrame with columns [date, ROE, OCF_NI_RATIO].
    date is the report date (quarterly period end) as datetime.
    """
    import akshare as ak

    raw = _ak_call_with_retry(
        ak.stock_financial_analysis_indicator,
        symbol=code,
        start_year="2010",
    )
    if raw is None or raw.empty:
        return None

    roe_col = _SINA_COLUMNS["ROE"]
    ocf_col = _SINA_COLUMNS["OCF_NI_RATIO"]

    cols_present = [c for c in [roe_col, ocf_col] if c in raw.columns]
    if not cols_present:
        return None

    df = raw[["日期"] + cols_present].copy()
    df.columns = ["date"] + [c.replace(roe_col, "ROE").replace(ocf_col, "OCF_NI_RATIO")
                              for c in cols_present]
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Convert percentage strings to float if needed
    for col in ["ROE", "OCF_NI_RATIO"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _compute_roe_trend(df_quarterly: pd.DataFrame) -> pd.Series:
    """ROE_trend = ROE(t) - ROE(t-4Q) (year-over-year change)."""
    if "ROE" not in df_quarterly.columns:
        return pd.Series(dtype=float)
    roe = df_quarterly.set_index("date")["ROE"]
    # Shift by 4 quarters (4 rows) for YoY comparison
    trend = roe - roe.shift(4)
    return trend.dropna()


def _compute_ocf_quality(df_quarterly: pd.DataFrame) -> pd.Series:
    """OCF_quality = operating_cash_flow / net_income (already in ratio form)."""
    if "OCF_NI_RATIO" not in df_quarterly.columns:
        return pd.Series(dtype=float)
    return df_quarterly.set_index("date")["OCF_NI_RATIO"].dropna()


def _compute_quarterly_feature(
    code: str,
    feature: str,
    cache_dir: Path,
    start: str,
    end: str,
) -> pd.Series | None:
    """Return a quarterly Series (PIT-lagged dates) for ROE_trend or OCF_quality."""
    cache_key = f"quarterly_{feature}"
    cpath = _cache_path(cache_dir, code, cache_key)

    if _is_cache_fresh(cpath):
        cached = _read_cache(cpath)
        if cached is not None and not cached.empty:
            s = cached["value"]
            s.index = pd.to_datetime(cached["date"])
            return s

    # Fetch raw quarterly data
    df_q = _fetch_quarterly_fundamental(code)
    if df_q is None or df_q.empty:
        return None

    if feature == "ROE_trend":
        series = _compute_roe_trend(df_q)
    elif feature == "OCF_quality":
        series = _compute_ocf_quality(df_q)
    else:
        return None

    if series.empty:
        return None

    # Apply PIT lag: shift report dates to earliest available date
    df_for_pit = pd.DataFrame({"date": series.index, "value": series.values})
    df_pit = _apply_pit_lag(df_for_pit, date_col="date")
    df_pit["date"] = pd.to_datetime(df_pit["date"])
    df_pit = df_pit.sort_values("date").reset_index(drop=True)

    # Deduplicate: if two quarters share the same PIT date, keep the most recent value
    df_pit = df_pit.groupby("date", as_index=False).last()
    df_pit = df_pit.sort_values("date").reset_index(drop=True)

    _write_cache(cpath, df_pit)

    s_pit = df_pit.set_index("date")["value"]
    return s_pit


# ── Reindex to daily trading calendar ────────────────────────────────────────

def _reindex_to_daily(
    series: pd.Series,
    trading_dates: pd.DatetimeIndex,
) -> pd.Series:
    """Forward-fill a sparse series onto a dense daily trading calendar."""
    # Deduplicate: keep last value per date before reindexing
    if series.index.duplicated().any():
        series = series.groupby(level=0).last()
    combined = series.reindex(series.index.union(trading_dates))
    combined = combined.sort_index().ffill()
    return combined.reindex(trading_dates)


# ── Cross-section rank normalisation ─────────────────────────────────────────

def _cross_section_rank_norm(df: pd.DataFrame) -> pd.DataFrame:
    """Rank-normalise each feature within each date's cross-section.

    Uses groupby.rank(pct=True) which is fully vectorised — O(N log N)
    overall — rather than a Python-level groupby.apply loop which is O(N·G)
    for G groups.

    pct=True computes rank / count, returning values in (0, 1].
    NaN values are excluded from ranking (na_option="keep") and stay NaN.
    """
    return df.groupby(level="datetime").rank(
        method="average", na_option="keep", pct=True
    )


# ── Main class ────────────────────────────────────────────────────────────────

class FundamentalDataLoader:
    """Load and cache fundamental features for A-share stocks.

    Parameters
    ----------
    cache_dir:
        Directory for Parquet cache files.  Defaults to
        ``~/.cache/alphaforge/fundamental``.

    Usage
    -----
    >>> loader = FundamentalDataLoader()
    >>> df = loader.load(
    ...     codes=["600519", "000001"],
    ...     start="2023-01-01",
    ...     end="2024-12-31",
    ...     features=["EP", "BP", "ROE_trend"],
    ... )
    # df has MultiIndex (datetime, instrument) and columns like ["fund_EP", ...]
    """

    SUPPORTED_FEATURES = {"EP", "BP", "ROE_trend", "OCF_quality"}
    DAILY_FEATURES     = {"EP", "BP"}
    QUARTERLY_FEATURES = {"ROE_trend", "OCF_quality"}

    def __init__(self, cache_dir: str = "~/.cache/alphaforge/fundamental") -> None:
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────

    def load(
        self,
        codes: list[str],
        start: str,
        end: str,
        features: list[str],
        trading_dates: "pd.DatetimeIndex | None" = None,
    ) -> pd.DataFrame:
        """Return MultiIndex DataFrame indexed by (datetime, instrument).

        Parameters
        ----------
        codes:
            6-digit A-share codes (no exchange prefix).
        start, end:
            Date range in "YYYY-MM-DD" format (inclusive).
        features:
            Subset of ``SUPPORTED_FEATURES``.
        trading_dates:
            Actual A-share trading calendar as DatetimeIndex.  Pass
            ``pd.DatetimeIndex(pd.to_datetime(global_calendar))`` from
            ``write_qlib_data`` to avoid date-alignment mismatches.
            Falls back to Qlib's calendar, then to ``bdate_range`` if neither
            is available.

        Returns
        -------
        pd.DataFrame
            MultiIndex (datetime, instrument), columns = [``fund_<feature>``, ...].
            All values in [0, 1] (cross-section rank normalised).
            No NaN values in the output.
        """
        unknown = set(features) - self.SUPPORTED_FEATURES
        if unknown:
            raise ValueError(f"Unsupported features: {unknown}. "
                             f"Supported: {self.SUPPORTED_FEATURES}")

        # Resolve trading calendar (A-share dates, not generic bdate_range)
        if trading_dates is None:
            try:
                from qlib.data import D as _D
                _cal = _D.calendar(start_time=start, end_time=end, freq="day")
                trading_dates = pd.DatetimeIndex(pd.to_datetime(_cal))
            except Exception:
                # Last resort: business-day approximation (imperfect for A-shares)
                trading_dates = pd.bdate_range(start=start, end=end, freq="B")
        # Ensure tz-naive for consistent matching
        if trading_dates.tz is not None:
            trading_dates = trading_dates.tz_localize(None)

        # Collect per-stock, per-feature series
        # Structure: {feature: {qlib_sym: Series(index=trading_dates)}}
        feature_data: dict[str, dict[str, pd.Series]] = {f: {} for f in features}

        for code in codes:
            qlib_sym = _to_qlib_sym(code)
            for feat in features:
                try:
                    series = self._load_one(code, feat, start, end)
                    if series is not None and not series.empty:
                        # Reindex to dense trading calendar
                        daily = _reindex_to_daily(series, trading_dates)
                        feature_data[feat][qlib_sym] = daily
                except Exception as exc:
                    logger.warning("Failed to load %s for %s: %s", feat, code, exc)

        if not any(feature_data[f] for f in features):
            logger.warning("No fundamental data loaded for any code/feature.")
            return pd.DataFrame()

        # Build MultiIndex DataFrame: (datetime, instrument) × features
        frames: list[pd.DataFrame] = []
        for feat in features:
            sym_dict = feature_data[feat]
            if not sym_dict:
                continue
            df_feat = pd.DataFrame(sym_dict, index=trading_dates)
            # Stack: rows = dates, cols = instruments → long format
            stacked = df_feat.stack(dropna=False)
            stacked.index.names = ["datetime", "instrument"]
            frames.append(stacked.rename(f"fund_{feat}"))

        if not frames:
            return pd.DataFrame()

        combined = pd.concat(frames, axis=1)

        # Cross-section rank normalisation per date
        combined = _cross_section_rank_norm(combined)

        # Fill remaining NaN with 0.5 (cross-section median after rank-norm)
        combined = combined.fillna(0.5)

        return combined

    # ── Internal per-feature loader ───────────────────────────────────────

    def _load_one(
        self,
        code: str,
        feature: str,
        start: str,
        end: str,
    ) -> pd.Series | None:
        """Load raw (possibly sparse) series for one code + feature."""
        if feature in self.DAILY_FEATURES:
            return _compute_daily_feature(code, feature, self.cache_dir, start, end)
        elif feature in self.QUARTERLY_FEATURES:
            return _compute_quarterly_feature(code, feature, self.cache_dir, start, end)
        return None

    # ── Convenience: prefetch a list of codes ─────────────────────────────

    def prefetch(
        self,
        codes: list[str],
        start: str,
        end: str,
        features: list[str],
    ) -> dict[str, list[str]]:
        """Pre-fetch and cache fundamental data; return success/failure report.

        Returns
        -------
        dict with keys "success" and "failed", each containing lists of codes.
        """
        success: list[str] = []
        failed:  list[str] = []

        for i, code in enumerate(codes, start=1):
            code_ok = True
            for feat in features:
                try:
                    series = self._load_one(code, feat, start, end)
                    if series is None or series.empty:
                        logger.warning("[%d/%d] %s: no data for %s",
                                       i, len(codes), code, feat)
                except Exception as exc:
                    logger.warning("[%d/%d] %s: error loading %s: %s",
                                   i, len(codes), code, feat, exc)
                    code_ok = False
            if code_ok:
                success.append(code)
            else:
                failed.append(code)

        return {"success": success, "failed": failed}
