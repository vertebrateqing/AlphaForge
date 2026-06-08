"""Data layer: AkShare → Parquet cache → Qlib binary format.

Functions
---------
fetch_bars(code, start, end)       — download/cache daily OHLCV from AkShare
fetch_benchmark(start, end)        — download CSI300 index daily bars
write_qlib_data(bars_dict, bench, qlib_dir)  — write Qlib binary files
"""

from __future__ import annotations

import json
import logging
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    pass

_log = logging.getLogger(__name__)

# Parquet cache lives next to scripts/ so the pipeline reuses the same cache
# whether invoked via scripts/run.py or directly.
_SCRIPTS_DIR = Path(__file__).parent.parent.parent.parent / "scripts"
CACHE_DIR = _SCRIPTS_DIR / ".cache"

FIELDS = ["open", "high", "low", "close", "volume", "factor", "vwap"]


# ──────────────────────────────────────────────────────────────────────────────
# Symbol helpers
# ──────────────────────────────────────────────────────────────────────────────

def _sina_sym(code: str) -> str:
    """Convert 6-digit A-share code to Sina/AkShare symbol (sh/sz prefix)."""
    return f"sh{code}" if code.startswith(("6", "9")) else f"sz{code}"


def to_qlib_sym(code: str) -> str:
    """Convert 6-digit A-share code to Qlib CN symbol (SH/SZ prefix)."""
    code = code.strip().upper()
    if code.startswith(("SH", "SZ")):
        return code
    return f"SH{code}" if code.startswith(("6", "9")) else f"SZ{code}"


# ──────────────────────────────────────────────────────────────────────────────
# fetch_bars — copied from scripts/loop_runner.py (with vwap/factor columns added)
# ──────────────────────────────────────────────────────────────────────────────

def fetch_bars(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Fetch OHLCV from AkShare with local Parquet cache.

    Returns a DataFrame with columns:
        date, open, high, low, close, volume, factor, vwap
    where factor=1.0 (prices are already qfq-adjusted) and
    vwap = (open+high+low+close)/4 (approximation from OHLC).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{symbol}.parquet"

    if cache.exists():
        try:
            df = pd.read_parquet(cache)
            if not df.empty and str(df["date"].max()) >= end:
                result = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
                return _add_derived_cols(result)
        except Exception:
            pass

    import akshare as ak  # type: ignore[import]

    try:
        raw = ak.stock_zh_a_daily(symbol=_sina_sym(symbol), adjust="qfq").reset_index()
    except Exception:
        return pd.DataFrame()

    if raw is None or raw.empty:
        return pd.DataFrame()

    raw["date"] = raw["date"].astype(str)
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        if c not in raw.columns:
            raw[c] = np.nan
    df = (
        raw[["date", "open", "high", "low", "close", "volume", "amount"]]
        .sort_values("date")
        .reset_index(drop=True)
    )
    try:
        df.to_parquet(cache, index=False)
    except Exception:
        pass

    result = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
    return _add_derived_cols(result)


def _add_derived_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Add factor=1.0 and vwap=(o+h+l+c)/4 columns if not already present."""
    if df.empty:
        return df
    df = df.copy()
    if "factor" not in df.columns:
        df["factor"] = 1.0
    if "vwap" not in df.columns:
        df["vwap"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    return df


# ──────────────────────────────────────────────────────────────────────────────
# fetch_benchmark — CSI300 index daily bars
# ──────────────────────────────────────────────────────────────────────────────

def fetch_benchmark(start: str, end: str, symbol: str = "SH000300") -> pd.DataFrame:
    """Fetch index daily bars from AkShare.

    Args:
        symbol: Qlib-style symbol (e.g. "SH000300", "SH000001"). Converted to
                AkShare lowercase format automatically (sh000300, sh000001).

    Returns a DataFrame with columns:
        date, open, high, low, close, volume, factor, vwap
    """
    import akshare as ak  # type: ignore[import]

    ak_symbol = symbol.lower()   # "SH000300" → "sh000300"
    df300 = ak.stock_zh_index_daily(symbol=ak_symbol).reset_index()
    df300["date"] = df300["date"].astype(str)
    df300["factor"] = 1.0
    df300 = df300.sort_values("date").reset_index(drop=True)

    # Ensure standard OHLCV columns exist
    for c in ["open", "high", "low", "close", "volume"]:
        if c not in df300.columns:
            df300[c] = np.nan
    df300["vwap"] = (df300["open"] + df300["high"] + df300["low"] + df300["close"]) / 4

    # Filter to requested date range
    df300 = df300[(df300["date"] >= start) & (df300["date"] <= end)].reset_index(drop=True)
    return df300


# ──────────────────────────────────────────────────────────────────────────────
# Risk-control filters (P0: hard exclusions)
# ──────────────────────────────────────────────────────────────────────────────

def get_st_symbols() -> set[str]:
    """Fetch current ST/ST* A-share symbols from AkShare.

    Returns a set of 6-digit codes (e.g. {"000001", "600000"}).
    Returns empty set on failure (non-fatal: just skip the filter).
    """
    import akshare as ak
    try:
        df = ak.stock_zh_a_st_em()
        # AkShare returns DataFrame with column '代码' (6-digit code)
        codes = df["代码"].astype(str).str.zfill(6).tolist()
        return set(codes)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("ST list fetch failed (%s) — skipping ST filter", exc)
        return set()


def fetch_fundamentals(codes: list[str]) -> dict[str, dict]:
    """Fetch floating market cap and latest annual BPS for each stock.

    Results are cached in scripts/.cache/fundamentals_YYYY-MM-DD.json with a
    24-hour TTL so repeated calls within the same day are instant.

    Returns:
        {code: {"float_cap_b": float,   # floating market cap 亿元 (0=unknown)
                "bps":         float}}  # latest annual BPS 每股净资产 (None=unknown)

    Note: uses AkShare real-time/latest-available data, not historical snapshots.
    Market cap has mild look-ahead bias for historical backtests; the BPS value
    is from the most recent completed annual report (fiscal year-end).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"fundamentals_{_date.today().isoformat()}.json"

    cached: dict[str, dict] = {}
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    missing = [c for c in codes if c not in cached]
    if not missing:
        return {c: cached.get(c, {"float_cap_b": 0.0, "bps": None}) for c in codes}

    _log.info("Fetching fundamentals for %d stocks (cache miss)...", len(missing))

    def _fetch_one(code: str) -> tuple[str, dict]:
        import akshare as ak
        result: dict = {"float_cap_b": 0.0, "bps": None}
        # ── Floating market cap ──────────────────────────────────────────────
        try:
            info = ak.stock_individual_info_em(symbol=code)
            info_d = dict(zip(info["item"], info["value"]))
            cap_yuan = float(info_d.get("流通市值", 0) or 0)
            result["float_cap_b"] = round(cap_yuan / 1e8, 4)
        except Exception:
            pass
        # ── BPS from latest annual report (按年度) ───────────────────────────
        try:
            df = ak.stock_financial_abstract_ths(symbol=code, indicator="按年度")
            if "每股净资产" in df.columns and "报告期" in df.columns:
                # Keep only fiscal year-end reports (YYYYMMDD ending in 1231)
                annual = df[df["报告期"].astype(str).str.endswith("1231")]
                if annual.empty:
                    annual = df  # fallback: use any period
                bps_series = pd.to_numeric(annual["每股净资产"], errors="coerce").dropna()
                if not bps_series.empty:
                    result["bps"] = float(bps_series.iloc[0])
        except Exception:
            pass
        return code, result

    # Parallel fetch (max_workers=5 to stay within AkShare rate limits)
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(_fetch_one, c): c for c in missing}
        done = 0
        for fut in as_completed(futures):
            code, data = fut.result()
            cached[code] = data
            done += 1
            if done % 100 == 0:
                _log.info("  fundamentals: %d/%d", done, len(missing))

    try:
        cache_file.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    return {c: cached.get(c, {"float_cap_b": 0.0, "bps": None}) for c in codes}


def filter_tradeable_universe(
    bars_dict: dict[str, pd.DataFrame],
    filter_st: bool = True,
    filter_suspended: bool = True,
    filter_new_listing: bool = True,
    min_price: float = 1.0,
    min_avg_volume_m: float = 50.0,
    suspended_days: int = 3,
    new_listing_days: int = 60,
    volume_ref_end: str | None = None,
    volume_lookback_days: int = 252,
    min_market_cap_b: float = 0.0,
    exclude_negative_net_assets: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    """Filter bars_dict to remove untradeable stocks.

    Args:
        volume_ref_end:              Use only data < this date for volume/price/
                                     suspension checks. Pass test_start to avoid
                                     look-ahead bias. None = use all data.
        volume_lookback_days:        Trading days before volume_ref_end to average
                                     for min_avg_volume_m check (default 252 ≈ 1yr).
        min_market_cap_b:            Minimum floating market cap in 亿元. 0 = disabled.
                                     Uses current AkShare data (slight look-ahead for
                                     historical backtests).
        exclude_negative_net_assets: If True, exclude stocks whose most recent annual
                                     report shows negative BPS (每股净资产 < 0).

    Returns:
        (filtered_bars_dict, exclusion_log)
        exclusion_log maps reason → list of excluded codes
    """
    exclusions: dict[str, list[str]] = {
        "st": [], "suspended": [], "new_listing": [],
        "min_price": [], "low_volume": [],
        "low_market_cap": [], "negative_net_assets": [],
    }

    # Fetch ST list once (do it only if filter_st=True)
    st_set: set[str] = get_st_symbols() if filter_st else set()

    # Pre-fetch fundamentals (market cap + BPS) if either filter is enabled.
    # One batch call before the main loop avoids per-stock AkShare overhead.
    fundamentals: dict[str, dict] = {}
    if min_market_cap_b > 0 or exclude_negative_net_assets:
        fundamentals = fetch_fundamentals(list(bars_dict.keys()))

    filtered: dict[str, pd.DataFrame] = {}
    for code, df in bars_dict.items():
        if df.empty:
            continue

        # Slice to reference window (≤ volume_ref_end) for all recency checks.
        # This avoids look-ahead bias: e.g. a stock may be illiquid in 2021 but
        # very liquid in 2026 — we must NOT use 2026 data to include it in 2021.
        if volume_ref_end is not None:
            df_ref = df[df["date"].astype(str) < volume_ref_end]
        else:
            df_ref = df

        if df_ref.empty:
            # Stock has no data before the reference date → skip
            exclusions["new_listing"].append(code)
            continue

        # P0-1: ST filter
        if filter_st and code in st_set:
            exclusions["st"].append(code)
            continue

        # P0-2: Suspension filter — last N days (in ref window) all have volume=0
        if filter_suspended:
            recent = df_ref.tail(suspended_days)
            if len(recent) >= suspended_days and (recent["volume"].fillna(0) == 0).all():
                exclusions["suspended"].append(code)
                continue

        # P0-3: New listing filter — trading days in ref window < new_listing_days
        if filter_new_listing and len(df_ref) < new_listing_days:
            exclusions["new_listing"].append(code)
            continue

        # P0-4: Minimum price filter — last close in ref window
        last_close = float(df_ref["close"].iloc[-1]) if "close" in df_ref.columns else 0.0
        if min_price > 0 and last_close < min_price:
            exclusions["min_price"].append(code)
            continue

        # P0-5: Minimum liquidity filter — avg daily turnover over lookback window
        if min_avg_volume_m > 0 and "volume" in df_ref.columns:
            vol_window = df_ref.tail(volume_lookback_days)
            avg_amount_m = (
                float((vol_window["volume"] * vol_window["close"]).mean()) / 1e6
            )
            if avg_amount_m < min_avg_volume_m:
                exclusions["low_volume"].append(code)
                continue

        # P0-6: Minimum floating market cap filter (使用 AkShare 最新数据，略有前视偏差)
        if min_market_cap_b > 0:
            cap_b = fundamentals.get(code, {}).get("float_cap_b", 0.0) or 0.0
            if cap_b > 0 and cap_b < min_market_cap_b:
                exclusions["low_market_cap"].append(code)
                continue
            # If cap_b == 0 (fetch failed), let the stock through rather than
            # incorrectly excluding it due to a data gap.

        # P0-7: Negative net assets filter (最近年报净资产为负)
        if exclude_negative_net_assets:
            bps = fundamentals.get(code, {}).get("bps", None)
            if bps is not None and bps < 0:
                exclusions["negative_net_assets"].append(code)
                continue

        filtered[code] = df

    return filtered, exclusions


# ──────────────────────────────────────────────────────────────────────────────
# write_qlib_data — consolidated from run_pipeline_full.py
# ──────────────────────────────────────────────────────────────────────────────

def write_qlib_data(
    bars_dict: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    qlib_dir: Path,
    benchmark_symbol: str = "SH000300",
) -> tuple[list[str], list[str]]:
    """Write bars_dict + benchmark to Qlib binary format.

    Rebuilds qlib_dir from scratch on every call (shutil.rmtree then mkdir).

    Args:
        bars_dict:        Mapping of 6-digit A-share code → DataFrame
                          (columns: date, open, high, low, close, volume, factor, vwap)
        benchmark_df:     Benchmark index DataFrame (same columns)
        qlib_dir:         Target directory (e.g. ~/.qlib/qlib_data/cn_data)
        benchmark_symbol: Qlib symbol for the benchmark (e.g. "SH000300", "SH000001")

    Returns:
        (global_calendar, qlib_symbols)
        global_calendar: sorted list of YYYY-MM-DD trading day strings
        qlib_symbols:    list of Qlib instrument names (e.g. ["SH600519", ...])
    """
    # ── Step 1: Build global calendar (union of all dates) ────────────────
    all_dates: set[str] = set()
    for df in bars_dict.values():
        all_dates.update(df["date"].astype(str))
    all_dates.update(benchmark_df["date"].astype(str))
    global_calendar = sorted(all_dates)

    # Extend calendar with 10 future weekdays so Qlib can always look up
    # "next trading day" from the last test date without IndexError.
    # (Qlib's get_step_time accesses calendar[index+1] for every trade step.)
    import datetime as _dt
    _last = _dt.date.fromisoformat(global_calendar[-1])
    _added, _i = 0, 1
    while _added < 10:
        _d = (_last + _dt.timedelta(days=_i)).isoformat()
        _i += 1
        if _dt.date.fromisoformat(_d).weekday() < 5:   # weekdays only
            global_calendar.append(_d)
            _added += 1

    date_to_idx = {d: i for i, d in enumerate(global_calendar)}
    n_days = len(global_calendar)

    # ── Step 2: Rebuild qlib_dir from scratch ─────────────────────────────
    # If Qlib binary already exists (e.g. parallel processes share the same dir),
    # skip the full rmtree rebuild to avoid race conditions — UNLESS the incoming
    # data is newer than what the binary was built from (incremental update needed).
    # We track the last REAL data date in a marker file to distinguish it from the
    # 10 synthetic future-weekday padding entries that extend the calendar.
    _cal_file    = qlib_dir / "calendars" / "day.txt"
    _marker_file = qlib_dir / ".last_data_date"   # format: "YYYY-MM-DD|BENCHMARK_SYM"
    if qlib_dir.exists() and _cal_file.exists():
        _existing_cal = [l.strip() for l in _cal_file.read_text().splitlines() if l.strip()]
        _last_real_date = max(all_dates) if all_dates else ""
        _marker_parts = (_marker_file.read_text().strip().split("|")
                         if _marker_file.exists() else ["", ""])
        _built_date, _built_bench = _marker_parts[0], (_marker_parts[1] if len(_marker_parts) > 1 else "")
        bench_sym_upper = benchmark_symbol.upper()
        if _last_real_date <= _built_date and bench_sym_upper == _built_bench:
            # Binary is up-to-date: no new data and same benchmark → reuse
            _existing_syms = [d.name.upper() for d in (qlib_dir / "features").iterdir()
                              if d.is_dir()] if (qlib_dir / "features").exists() else []
            return _existing_cal, _existing_syms
        # New data or benchmark changed → fall through to full rebuild
    if qlib_dir.exists():
        shutil.rmtree(qlib_dir)
    qlib_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 3: Write calendars/day.txt ──────────────────────────────────
    (qlib_dir / "calendars").mkdir(exist_ok=True)
    (qlib_dir / "calendars" / "day.txt").write_text(
        "\n".join(global_calendar) + "\n"
    )

    # ── Step 4: Write features for each stock ────────────────────────────
    inst_lines: list[str] = []
    qlib_symbols: list[str] = []

    for code, df in bars_dict.items():
        qsym = to_qlib_sym(code)
        dates = df["date"].astype(str).tolist()
        _write_bin(qlib_dir / "features" / qsym.lower(), df, dates, date_to_idx, n_days)
        inst_lines.append(f"{qsym}\t{dates[0]}\t{dates[-1]}")
        qlib_symbols.append(qsym)

    # ── Step 5: Write features for benchmark index ───────────────────────
    bench_sym_upper = benchmark_symbol.upper()   # e.g. "SH000300"
    bench_sym_lower = benchmark_symbol.lower()   # e.g. "sh000300"
    dates_bench = benchmark_df["date"].astype(str).tolist()
    _write_bin(
        qlib_dir / "features" / bench_sym_lower,
        benchmark_df,
        dates_bench,
        date_to_idx,
        n_days,
    )
    inst_lines.append(f"{bench_sym_upper}\t{dates_bench[0]}\t{dates_bench[-1]}")

    # ── Step 6: Write instruments/all.txt and instruments/custom.txt ──────
    inst_dir = qlib_dir / "instruments"
    inst_dir.mkdir(exist_ok=True)
    (inst_dir / "all.txt").write_text("\n".join(inst_lines) + "\n")
    stock_lines = [line for line in inst_lines if bench_sym_upper not in line]
    (inst_dir / "custom.txt").write_text("\n".join(stock_lines) + "\n")

    # ── Step 7: Write marker (date|benchmark) ────────────────────────────
    # Used by the early-return guard: rebuild when new data OR benchmark changes.
    _last_real = max(all_dates) if all_dates else ""
    (qlib_dir / ".last_data_date").write_text(f"{_last_real}|{benchmark_symbol.upper()}")

    return global_calendar, qlib_symbols


def _write_bin(
    feat_dir: Path,
    df: pd.DataFrame,
    dates: list[str],
    date_to_idx: dict[str, int],
    n_days: int,
) -> None:
    """Write one symbol's feature directory in Qlib binary format.

    File format per field:
      - 1 float32  : start_index (first calendar day with actual data)
      - N float32  : values from start_index to end of calendar
    NaN-based start_index detection: first non-NaN value determines start.
    """
    feat_dir.mkdir(parents=True, exist_ok=True)

    for field in FIELDS:
        # L2 fix: initialize with NaN to distinguish "no data yet" from
        # "legitimately zero" (e.g. volume=0 on suspension days).
        arr = np.full(n_days, np.nan, dtype=np.float32)

        if field == "vwap":
            col = (
                (df["open"] + df["high"] + df["low"] + df["close"]) / 4
            ).astype(float).values
        elif field == "factor":
            col = np.ones(len(df), dtype=np.float32)
        elif field in df.columns:
            col = df[field].astype(float).values
        else:
            col = np.zeros(len(df), dtype=np.float32)

        for i, d in enumerate(dates):
            if d in date_to_idx:
                arr[date_to_idx[d]] = col[i]

        # Detect first day with actual data (NaN = stock not yet listed)
        first = next((i for i, v in enumerate(arr) if not np.isnan(v)), 0)
        arr = np.nan_to_num(arr, nan=0.0)

        with open(feat_dir / f"{field}.day.bin", "wb") as fh:
            fh.write(struct.pack("<f", float(first)))
            fh.write(struct.pack(f"<{n_days - first}f", *arr[first:]))


def get_stock_names(codes: list[str]) -> dict[str, str]:
    """Return {6-digit-code: stock-name} for the given codes.

    Tries AkShare's stock name API; falls back to empty string on failure.
    Results are cached in memory for the duration of the process.
    """
    import akshare as ak

    # 内存缓存，避免重复拉取
    if not hasattr(get_stock_names, "_cache"):
        get_stock_names._cache = {}

    missing = [c for c in codes if c not in get_stock_names._cache]
    if missing:
        try:
            # ak.stock_info_a_code_name() 返回 DataFrame with columns: code, name
            df = ak.stock_info_a_code_name()
            df["code"] = df["code"].astype(str).str.zfill(6)
            mapping = dict(zip(df["code"], df["name"]))
            get_stock_names._cache.update(mapping)
        except Exception:
            # 如果 API 失败，用空字符串填充
            for c in missing:
                get_stock_names._cache.setdefault(c, "")

    return {c: get_stock_names._cache.get(c, "") for c in codes}
