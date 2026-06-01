"""
AlphaForge Auto-Research Loop Runner
=====================================
One complete iteration:
  1. Read config.json
  2. Fetch market data (cached)
  3. Hard-filter universe
  4. Train model with current hyperparams
  5. Score all stocks (hybrid: ML + factor)
  6. Simulate monthly-rebalance backtest
  7. Compute metrics
  8. Write result to loop_history.jsonl
  9. Exit 0 (improvement over baseline) or 1 (no improvement)

Claude reads loop_history.jsonl and decides what to change in config.json.
"""

from __future__ import annotations

import sys
import os
import json
import time
import warnings
import calendar
from datetime import date, datetime
from pathlib import Path

warnings.filterwarnings("ignore")

SCRIPTS_DIR  = Path(__file__).parent
BACKEND_DIR  = SCRIPTS_DIR.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import pandas as pd

CONFIG_FILE  = SCRIPTS_DIR / "config.json"
HISTORY_FILE = SCRIPTS_DIR / "loop_history.jsonl"
CACHE_DIR    = SCRIPTS_DIR / ".cache"
CACHE_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────

def load_config() -> dict:
    with open(CONFIG_FILE) as f:
        return json.load(f)


def _months_ago(n: int) -> str:
    today = date.today()
    month = today.month - n
    year  = today.year + (month - 1) // 12
    month = (month - 1) % 12 + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(today.day, last_day)).strftime("%Y-%m-%d")


# ─────────────────────────────────────────────
# Data fetch (Sina, cached)
# ─────────────────────────────────────────────

def _sina_sym(code: str) -> str:
    return f"sh{code}" if code.startswith(("6", "9")) else f"sz{code}"


def fetch_bars(symbol: str, start: str, end: str) -> pd.DataFrame:
    cache = CACHE_DIR / f"{symbol}.parquet"
    if cache.exists():
        try:
            df = pd.read_parquet(cache)
            if not df.empty and str(df["date"].max()) >= end:
                return df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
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
    df = raw[["date", "open", "high", "low", "close", "volume", "amount"]].sort_values("date").reset_index(drop=True)
    try:
        df.to_parquet(cache, index=False)
    except Exception:
        pass
    return df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)


def get_universe(cfg: dict) -> list[str]:
    import akshare as ak  # type: ignore[import]
    u = cfg["data"]["universe"]
    if u == "csi300":
        try:
            df = ak.index_stock_cons_weight_csindex(symbol="000300")
            return df["成分券代码"].astype(str).str.zfill(6).tolist()
        except Exception:
            pass
    elif u == "csi500":
        try:
            df = ak.index_stock_cons_weight_csindex(symbol="000905")
            return df["成分券代码"].astype(str).str.zfill(6).tolist()
        except Exception:
            pass
    # fallback: top-50 liquid stocks
    return [
        "600519","000858","601318","600036","000001","600900","601166",
        "600276","000651","002415","600887","601888","000333","002594",
        "600309","601012","000568","002714","600406","603259","601601",
        "600031","000725","601899","002352","600028","601628","000776",
        "600030","601398","601288","601988","600000","600016","601328",
        "600104","000002","601919","600048","601186","600585","002304",
        "601658","000063","600837","601138","600196","601211","002460","600690",
    ]


def fetch_all(universe: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    bars: dict[str, pd.DataFrame] = {}
    print(f"  Loading {len(universe)} stocks ({start}~{end})…", flush=True)
    for i, sym in enumerate(universe, 1):
        df = fetch_bars(sym, start, end)
        if not df.empty and len(df) >= 60:
            bars[sym] = df
        if i % 50 == 0:
            print(f"    {i}/{len(universe)}  loaded={len(bars)}", flush=True)
        # throttle only if no cache
        if not (CACHE_DIR / f"{sym}.parquet").exists():
            time.sleep(0.3)
    print(f"  Done: {len(bars)}/{len(universe)} valid", flush=True)
    return bars


# ─────────────────────────────────────────────
# Factor computation
# ─────────────────────────────────────────────

# ── 全量因子库 ──────────────────────────────────────────────────────────────
# 参考：WorldQuant Alpha101、Qlib Alpha158、国内券商多因子报告
# 分类：动量(MOM)、均值回归(REV)、波动率(VOL)、成交量(VOL2)、
#       技术指标(TECH)、价格结构(STRUCT)、自动挖掘(AUTO)
#
# AUTO 因子是通过对现有因子做数学变换自动生成的合成因子，
# 名称格式：auto_{op}_{base}，例如 auto_log_momentum_20d
# ──────────────────────────────────────────────────────────────────────────

# 所有内置因子 + 方向（+1=越高越好，-1=越低越好）
ALL_FACTORS: dict[str, int] = {
    # --- 动量类 ---
    "momentum_1d":         1,   # 日收益（反转信号，短周期）
    "momentum_5d":         1,
    "momentum_10d":        1,
    "momentum_20d":        1,
    "momentum_60d":        1,   # 中期动量
    "momentum_120d":       1,   # 长期动量（12个月效应）
    # --- 均值回归 ---
    "reversal_1d":        -1,   # 短期反转（日内冲高后回落）
    "reversal_5d":        -1,
    # --- 波动率类 ---
    "volatility_5d":      -1,
    "volatility_20d":     -1,
    "volatility_60d":     -1,
    "downside_vol_20d":   -1,   # 下行波动率
    # --- 技术指标 ---
    "rsi_6":               1,
    "rsi_14":              1,
    "rsi_26":              1,
    "macd_signal":         1,
    "macd_hist":           1,   # MACD柱（动量加速）
    "bollinger_pct":       1,
    "bollinger_width":    -1,   # 布林带宽度（波动率代理）
    "atr_14":             -1,   # 平均真实波幅
    # --- 均线相关 ---
    "price_to_ma5":        1,
    "price_to_ma10":       1,
    "price_to_ma20":       1,
    "price_to_ma60":       1,
    "ma5_to_ma20":         1,   # 金叉信号
    "ma20_to_ma60":        1,
    # --- 成交量类 ---
    "volume_ratio_5d":     1,
    "volume_ratio_10d":    1,
    "turnover_proxy":      1,
    "volume_momentum":     1,   # 成交量动量（量价齐升）
    "price_volume_corr":   1,   # 价量相关性
    # --- 价格结构 ---
    "high_low_range_5d":  -1,
    "high_low_range_20d": -1,
    "close_to_high_20d":   1,   # 价格在近期高点位置
    "close_to_low_20d":   -1,   # 距近期低点
    "gap_up":              1,   # 跳空缺口
    # --- 自动挖掘因子（数学变换合成）---
    "auto_log_momentum_20d":    1,   # log(1 + momentum_20d)
    "auto_rank_rsi_14":         1,   # RSI分位数排名
    "auto_mom_vol_ratio":       1,   # momentum_20d / volatility_20d（风险调整动量）
    "auto_vol_trend":          -1,   # volatility_20d / volatility_60d（波动率趋势）
    "auto_price_accel":         1,   # momentum_5d - momentum_20d（动量加速度）
    "auto_volume_surprise":     1,   # (volume_ratio_5d - 1) * momentum_5d（放量涨）
}


def compute_factor(name: str, bars: pd.DataFrame) -> float | None:
    """Compute a single factor value from OHLCV bars. Returns None if insufficient data."""
    if len(bars) < 30:
        return None
    c  = bars["close"].astype(float).values
    v  = bars["volume"].astype(float).values
    h  = bars["high"].astype(float).values
    lo = bars["low"].astype(float).values
    try:
        # ── 动量 ──
        if name == "momentum_1d":
            return float(c[-1] / c[-2] - 1) if len(c) >= 2 else None
        if name == "momentum_5d":
            return float(c[-1] / c[-6] - 1) if len(c) >= 6 else None
        if name == "momentum_10d":
            return float(c[-1] / c[-11] - 1) if len(c) >= 11 else None
        if name == "momentum_20d":
            return float(c[-1] / c[-21] - 1) if len(c) >= 21 else None
        if name == "momentum_60d":
            return float(c[-1] / c[-61] - 1) if len(c) >= 61 else None
        if name == "momentum_120d":
            return float(c[-1] / c[-121] - 1) if len(c) >= 121 else None

        # ── 反转 ──
        if name == "reversal_1d":
            return float(c[-2] / c[-3] - 1) if len(c) >= 3 else None
        if name == "reversal_5d":
            return float(c[-6] / c[-11] - 1) if len(c) >= 11 else None

        # ── 波动率 ──
        def _vol(n: int) -> float | None:
            if len(c) <= n: return None
            return float(np.std(np.diff(c[-(n+1):]) / c[-(n+1):-1]))
        if name == "volatility_5d":  return _vol(5)
        if name == "volatility_20d": return _vol(20)
        if name == "volatility_60d": return _vol(60)
        if name == "downside_vol_20d":
            if len(c) < 21: return None
            rets = np.diff(c[-21:]) / c[-21:-1]
            down = rets[rets < 0]
            return float(np.std(down)) if len(down) > 2 else 0.0

        # ── RSI ──
        def _rsi(n: int) -> float | None:
            if len(c) < n + 1: return None
            d = np.diff(c[-(n+1):])
            g = np.mean(np.maximum(d, 0)); l = np.mean(np.maximum(-d, 0))
            rs = g / l if l > 1e-10 else 100
            return float(100 - 100 / (1 + rs))
        if name == "rsi_6":  return _rsi(6)
        if name == "rsi_14": return _rsi(14)
        if name == "rsi_26": return _rsi(26)

        # ── MACD ──
        if name in ("macd_signal", "macd_hist"):
            if len(c) < 35: return None
            cs = pd.Series(c)
            macd_line = cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()
            signal    = macd_line.ewm(span=9, adjust=False).mean()
            if name == "macd_signal": return float(signal.iloc[-1])
            return float((macd_line - signal).iloc[-1])

        # ── 布林带 ──
        if name in ("bollinger_pct", "bollinger_width"):
            if len(c) < 20: return None
            ma = np.mean(c[-20:]); std = np.std(c[-20:])
            u = ma + 2*std; l = ma - 2*std
            if name == "bollinger_width":
                return float((u - l) / ma) if ma > 0 else None
            return float(np.clip((c[-1]-l)/(u-l) if (u-l)>1e-10 else 0.5, 0, 1))

        # ── ATR ──
        if name == "atr_14":
            if len(h) < 15: return None
            trs = [max(h[i]-lo[i], abs(h[i]-c[i-1]), abs(lo[i]-c[i-1]))
                   for i in range(-14, 0)]
            return float(np.mean(trs))

        # ── 均线 ──
        def _ma(n: int) -> float | None:
            return float(np.mean(c[-n:])) if len(c) >= n else None
        if name == "price_to_ma5":  return (c[-1]/_ma(5)) if _ma(5) else None
        if name == "price_to_ma10": return (c[-1]/_ma(10)) if _ma(10) else None
        if name == "price_to_ma20": return (c[-1]/_ma(20)) if _ma(20) else None
        if name == "price_to_ma60": return (c[-1]/_ma(60)) if _ma(60) else None
        if name == "ma5_to_ma20":
            m5, m20 = _ma(5), _ma(20)
            return float(m5/m20) if m5 and m20 else None
        if name == "ma20_to_ma60":
            m20, m60 = _ma(20), _ma(60)
            return float(m20/m60) if m20 and m60 else None

        # ── 成交量 ──
        def _vma(n: int) -> float | None:
            return float(np.mean(v[-n:])) if len(v) >= n else None
        if name == "volume_ratio_5d":
            vm5, vm20 = _vma(5), _vma(20)
            return float(vm5/vm20) if vm5 and vm20 else None
        if name == "volume_ratio_10d":
            vm10, vm20 = _vma(10), _vma(20)
            return float(vm10/vm20) if vm10 and vm20 else None
        if name == "turnover_proxy":
            return float(v[-1] / np.mean(v[-20:])) if len(v) >= 20 else None
        if name == "volume_momentum":
            if len(v) < 11: return None
            return float(np.mean(v[-5:]) / np.mean(v[-11:-5]) - 1)
        if name == "price_volume_corr":
            if len(c) < 20: return None
            return float(np.corrcoef(c[-20:], v[-20:])[0, 1])

        # ── 价格结构 ──
        if name == "high_low_range_5d":
            return float(np.mean((h[-5:]-lo[-5:])/np.maximum(lo[-5:],1e-10))) if len(h) >= 5 else None
        if name == "high_low_range_20d":
            return float(np.mean((h[-20:]-lo[-20:])/np.maximum(lo[-20:],1e-10))) if len(h) >= 20 else None
        if name == "close_to_high_20d":
            if len(h) < 20: return None
            max_h = np.max(h[-20:])
            return float(c[-1] / max_h) if max_h > 0 else None
        if name == "close_to_low_20d":
            if len(lo) < 20: return None
            min_l = np.min(lo[-20:])
            return float(c[-1] / min_l) if min_l > 0 else None
        if name == "gap_up":
            return float(c[-1] / h[-2] - 1) if len(c) >= 2 else None

        # ── 自动挖掘合成因子 ──
        if name == "auto_log_momentum_20d":
            m = compute_factor("momentum_20d", bars)
            return float(np.log1p(max(m, -0.99))) if m is not None else None
        if name == "auto_rank_rsi_14":
            r = compute_factor("rsi_14", bars)
            return float(r / 100.0) if r is not None else None
        if name == "auto_mom_vol_ratio":
            m = compute_factor("momentum_20d", bars)
            vol = compute_factor("volatility_20d", bars)
            return float(m / vol) if m is not None and vol and vol > 1e-6 else None
        if name == "auto_vol_trend":
            v20 = compute_factor("volatility_20d", bars)
            v60 = compute_factor("volatility_60d", bars)
            return float(v20 / v60) if v20 is not None and v60 and v60 > 1e-6 else None
        if name == "auto_price_accel":
            m5  = compute_factor("momentum_5d", bars)
            m20 = compute_factor("momentum_20d", bars)
            return float(m5 - m20) if m5 is not None and m20 is not None else None
        if name == "auto_volume_surprise":
            vr = compute_factor("volume_ratio_5d", bars)
            m5 = compute_factor("momentum_5d", bars)
            return float((vr - 1) * m5) if vr is not None and m5 is not None else None

    except Exception:
        return None
    return None


def zscore(arr: np.ndarray) -> np.ndarray:
    s = np.std(arr)
    return np.clip((arr - np.mean(arr)) / s, -3, 3) if s > 1e-10 else np.zeros_like(arr)


# ─────────────────────────────────────────────
# Auto factor mining: rank all factors by IC
# ─────────────────────────────────────────────

def mine_factors(
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    forward_days: int = 5,
    top_n: int = 12,
    candidate_factors: list[str] | None = None,
) -> list[tuple[str, float]]:
    """Compute cross-sectional IC for all candidate factors.

    For each factor, compute IC = spearman corr(factor_value, forward_return)
    averaged across all dates in the sample. Return factors ranked by |IC|.

    Returns list of (factor_name, mean_ic) sorted by |mean_ic| descending.
    """
    if candidate_factors is None:
        candidate_factors = list(ALL_FACTORS.keys())

    print(f"  Mining {len(candidate_factors)} candidate factors…", flush=True)

    # Build date index from union bars (use last 252 trading days for IC estimation)
    all_dates: list[str] = sorted({
        d for df in bars.values() for d in df["date"].astype(str).tolist()
    })
    if len(all_dates) > 252:
        all_dates = all_dates[-252:]

    ic_scores: dict[str, list[float]] = {f: [] for f in candidate_factors}

    for date_str in all_dates[:-forward_days:5]:   # sample every 5 days for speed
        # Compute factor values cross-sectionally
        fwd_returns: dict[str, float] = {}
        factor_vals: dict[str, dict[str, float]] = {f: {} for f in candidate_factors}

        for sym in symbols:
            df = bars.get(sym)
            if df is None: continue
            idx = df[df["date"] == date_str].index
            if len(idx) == 0: continue
            i = idx[0]
            if i + forward_days >= len(df): continue

            fwd = float(df.iloc[i + forward_days]["close"] / df.iloc[i]["close"] - 1)
            fwd_returns[sym] = fwd

            window = df.iloc[max(0, i-59):i+1]
            for fname in candidate_factors:
                val = compute_factor(fname, window)
                if val is not None and not np.isnan(val) and not np.isinf(val):
                    factor_vals[fname][sym] = val

        if len(fwd_returns) < 10:
            continue

        for fname in candidate_factors:
            fv = factor_vals[fname]
            common = [s for s in fv if s in fwd_returns]
            if len(common) < 10:
                continue
            f_arr = np.array([fv[s] for s in common])
            r_arr = np.array([fwd_returns[s] for s in common])
            # Spearman rank correlation
            from scipy.stats import spearmanr  # type: ignore[import]
            try:
                corr, _ = spearmanr(f_arr, r_arr)
                if not np.isnan(corr):
                    ic_scores[fname].append(float(corr))
            except Exception:
                pass

    # Summarise
    results: list[tuple[str, float]] = []
    for fname, ics in ic_scores.items():
        if len(ics) >= 5:
            mean_ic = float(np.mean(ics))
            # Flip sign for negative-direction factors so ranking is consistent
            direction = ALL_FACTORS.get(fname, 1)
            results.append((fname, mean_ic * direction))

    results.sort(key=lambda x: abs(x[1]), reverse=True)

    print(f"  Top-5 factors by |IC|:", flush=True)
    for fname, ic in results[:5]:
        print(f"    {fname:<30} IC={ic:+.4f}", flush=True)

    return results[:top_n]


def select_factors_by_ic(
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    forward_days: int = 5,
    top_n: int = 10,
) -> dict[str, dict[str, float]]:
    """Mine all factors, return top-N as config-ready factor dict with IC-based weights."""
    ranked = mine_factors(symbols, bars, forward_days=forward_days, top_n=top_n)
    result: dict[str, dict[str, float]] = {}
    for fname, ic in ranked:
        direction = ALL_FACTORS.get(fname, 1)
        # Weight proportional to |IC|, normalised to max 3.0
        abs_ic = abs(ic)
        weight = round(min(abs_ic * 20, 3.0), 2)   # IC=0.05 → weight=1.0
        weight = max(weight, 0.3)                    # floor at 0.3
        result[fname] = {"weight": weight, "direction": direction}
    return result


# ─────────────────────────────────────────────
# Hard filter
# ─────────────────────────────────────────────

def hard_filter(universe: list[str], bars: dict[str, pd.DataFrame], cfg: dict) -> list[str]:
    f = cfg["selection"]["filter"]
    passed = []
    for sym in universe:
        df = bars.get(sym)
        if df is None or len(df) < 60:
            continue
        last = df.iloc[-1]
        close = float(last["close"])
        if close < f["min_price"] or close > f["max_price"]:
            continue
        if float(last.get("volume", 1)) < 1:
            continue
        if "amount" in df.columns:
            avg_amt = df["amount"].astype(float).tail(20).mean()
            if avg_amt < f["min_turnover_million"] * 1e4:
                continue
        if len(df) >= 6:
            if close / float(df.iloc[-6]["close"]) - 1 > f["max_recent_return_5d"]:
                continue
        passed.append(sym)
    return passed


# ─────────────────────────────────────────────
# ML training dataset
# ─────────────────────────────────────────────

def build_dataset(
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    factor_names: list[str],
    train_end: str,
    forward_days: int,
) -> tuple[pd.DataFrame, pd.Series]:
    rows = []
    for sym in symbols:
        df = bars.get(sym)
        if df is None: continue
        tdf = df[df["date"] <= train_end].reset_index(drop=True)
        if len(tdf) < 60: continue
        closes = tdf["close"].astype(float).values
        fwd = pd.Series(closes).shift(-forward_days) / pd.Series(closes) - 1
        for i in range(30, len(tdf) - forward_days):
            w = tdf.iloc[max(0, i-59):i+1]
            fv = {n: compute_factor(n, w) for n in factor_names}
            if sum(v is not None for v in fv.values()) < max(3, len(factor_names)//2):
                continue
            lbl = fwd.iloc[i]
            if pd.isna(lbl): continue
            row = {"symbol": sym, "label": float(lbl)}
            row.update({n: (v if v is not None else 0.0) for n, v in fv.items()})
            rows.append(row)
    if not rows:
        return pd.DataFrame(), pd.Series(dtype=float)
    data = pd.DataFrame(rows)
    feat_cols = [c for c in data.columns if c not in ("symbol", "label")]
    return data[feat_cols].fillna(0), data["label"]


def train_model(X: pd.DataFrame, y: pd.Series, cfg: dict):
    hp = cfg["model"]["hyperparams"]
    mtype = cfg["model"]["type"]
    split = int(len(X) * 0.8)
    Xtr, Xv = X.iloc[:split], X.iloc[split:]
    ytr, yv = y.iloc[:split], y.iloc[split:]
    if mtype == "lightgbm":
        try:
            import lightgbm as lgb  # type: ignore[import]
            m = lgb.LGBMRegressor(verbose=-1, **hp)
            m.fit(Xtr.values, ytr.values,
                  eval_set=[(Xv.values, yv.values)],
                  callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)])
            return m
        except (ImportError, OSError) as e:
            print(f"  lightgbm unavailable ({e.__class__.__name__}), trying xgboost…")
    if mtype in ("xgboost", "lightgbm"):
        try:
            import xgboost as xgb  # type: ignore[import]
            m = xgb.XGBRegressor(verbosity=0, **{k: v for k, v in hp.items()
                                                  if k in ("n_estimators","learning_rate","max_depth","colsample_bytree","subsample")})
            m.fit(Xtr.values, ytr.values, eval_set=[(Xv.values, yv.values)], verbose=False)
            return m
        except (ImportError, OSError, Exception) as e:
            if "libxgboost" in str(e) or "libomp" in str(e) or "XGBoostError" in type(e).__name__:
                print(f"  xgboost unavailable ({e.__class__.__name__}), using sklearn GBR…")
            else:
                raise
    from sklearn.ensemble import GradientBoostingRegressor  # type: ignore[import]
    m = GradientBoostingRegressor(n_estimators=min(hp.get("n_estimators",100),100),
                                   max_depth=hp.get("max_depth",4), learning_rate=hp.get("learning_rate",0.05))
    m.fit(Xtr.values, ytr.values)
    return m


# ─────────────────────────────────────────────
# Hybrid scoring
# ─────────────────────────────────────────────

def hybrid_score(
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    factor_cfg: dict,
    model,
    feature_names: list[str],
    alpha: float,
) -> dict[str, float]:
    fmat: dict[str, dict[str, float]] = {}
    ml_raw: dict[str, float] = {}
    for sym in symbols:
        df = bars.get(sym)
        if df is None or len(df) < 30: continue
        fv = {n: compute_factor(n, df) for n in factor_cfg}
        if sum(v is not None for v in fv.values()) < 3: continue
        fmat[sym] = {n: (v or 0.0) for n, v in fv.items()}
        if model is not None:
            vec = np.array([fmat[sym].get(n, 0.0) for n in feature_names]).reshape(1, -1)
            try:
                ml_raw[sym] = float(model.predict(vec)[0])
            except Exception:
                ml_raw[sym] = 0.0

    if not fmat:
        return {}

    valid = list(fmat.keys())

    # factor z-score
    fscore = np.zeros(len(valid))
    for fname, fcfg in factor_cfg.items():
        vals = np.array([fmat[s].get(fname, np.nan) for s in valid])
        mask = ~np.isnan(vals)
        if mask.sum() < 5: continue
        z = np.zeros(len(valid))
        z[mask] = zscore(vals[mask]) * fcfg["direction"]
        fscore += fcfg["weight"] * z
    fscore = zscore(fscore)

    # ml z-score
    if ml_raw:
        mvals = np.array([ml_raw.get(s, 0.0) for s in valid])
        mscore = zscore(mvals)
    else:
        mscore = np.zeros(len(valid))

    hybrid = alpha * mscore + (1 - alpha) * fscore
    return {sym: float(hybrid[i]) for i, sym in enumerate(valid)}


# ─────────────────────────────────────────────
# Monthly-rebalance backtest
# ─────────────────────────────────────────────

def run_backtest(
    bars: dict[str, pd.DataFrame],
    factor_cfg: dict,
    model,
    feature_names: list[str],
    alpha: float,
    top_n: int,
    cfg: dict,
) -> dict:
    """Simulate monthly rebalance: each month select top-N, hold equal weight."""
    bc = cfg["backtest"]
    start, end = bc["start_date"], bc["end_date"]
    capital = float(bc["initial_capital"])
    commission = float(bc["commission_rate"])
    slippage   = float(bc["slippage"])

    # Build date index from union of all bars
    all_dates: list[str] = sorted({
        d for df in bars.values()
        for d in df["date"].astype(str).tolist()
        if start <= d <= end
    })
    if not all_dates:
        return {}

    # Monthly rebalance dates: first trading day of each month
    rebalance_dates: set[str] = set()
    prev_month = ""
    for d in all_dates:
        m = d[:7]
        if m != prev_month:
            rebalance_dates.add(d)
            prev_month = m

    # Index bars by symbol/date → both close (for valuation) and open (for T+1 execution)
    close_idx: dict[str, dict[str, float]] = {}
    open_idx:  dict[str, dict[str, float]] = {}
    for sym, df in bars.items():
        close_idx[sym] = dict(zip(df["date"].astype(str), df["close"].astype(float)))
        open_idx[sym]  = dict(zip(df["date"].astype(str), df["open"].astype(float)))

    portfolio_value = capital
    cash = capital
    positions: dict[str, float] = {}  # sym -> shares
    pos_cost:  dict[str, float] = {}  # sym -> cost per share

    daily_values: list[dict] = []
    trades: list[dict] = []
    current_selection: list[str] = []

    # T+1 deferred queues: (sym, shares_or_alloc, signal_date)
    deferred_sells: list[tuple[str, float]] = []   # (sym, shares)
    deferred_buys:  list[tuple[str, float]] = []   # (sym, alloc_cash)

    for date_str in all_dates:

        # ── Execute T+1 deferred orders from previous session ──────────────
        # 用今日开盘价成交昨日信号
        for sym, shares in deferred_sells:
            if positions.get(sym, 0) <= 0:
                continue
            exec_px = open_idx.get(sym, {}).get(date_str) or close_idx.get(sym, {}).get(date_str, 0)
            if exec_px <= 0:
                continue
            exec_px *= (1 - slippage)
            proceeds = shares * exec_px * (1 - commission)
            pnl = proceeds - pos_cost.get(sym, exec_px) * shares
            cash += proceeds
            trades.append({"date": date_str, "symbol": sym, "side": "sell",
                           "shares": shares, "price": exec_px, "pnl": pnl})
            del positions[sym]
            pos_cost.pop(sym, None)

        # 先卖再买（卖出释放资金后才知道可用资金）
        new_buys_cash = cash * 0.95
        n_buys = len(deferred_buys)
        if n_buys > 0:
            alloc_per = new_buys_cash / n_buys
        for sym, _ in deferred_buys:
            if sym in positions:
                continue
            exec_px = open_idx.get(sym, {}).get(date_str) or close_idx.get(sym, {}).get(date_str, 0)
            if exec_px <= 0:
                continue
            exec_px *= (1 + slippage)
            shares = (alloc_per // (exec_px * 100)) * 100
            if shares <= 0:
                continue
            cost = shares * exec_px * (1 + commission)
            if cost > cash:
                continue
            cash -= cost
            positions[sym] = shares
            pos_cost[sym] = exec_px
            trades.append({"date": date_str, "symbol": sym, "side": "buy",
                           "shares": shares, "price": exec_px, "pnl": 0.0})

        deferred_sells = []
        deferred_buys  = []

        # ── Generate today's signals (T日收盘后产生，T+1执行）──────────────
        if date_str in rebalance_dates:
            avail = [s for s in close_idx if date_str in close_idx[s]]
            filt  = hard_filter(avail, bars, cfg)
            sub_bars = {
                s: bars[s][bars[s]["date"] <= date_str].reset_index(drop=True)
                for s in filt if s in bars
            }
            scores = hybrid_score(filt, sub_bars, factor_cfg, model, feature_names, alpha)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            new_sel = [s for s, _ in ranked[:top_n]]

            # Queue sells: positions not in new selection
            for sym in list(positions):
                if sym not in new_sel:
                    deferred_sells.append((sym, positions[sym]))

            # Queue buys: new symbols not currently held
            for sym in new_sel:
                if sym not in positions:
                    deferred_buys.append((sym, 0.0))   # alloc calculated at execution

            current_selection = new_sel

        # ── Daily portfolio valuation (use today's close) ──────────────────
        val = cash
        for sym, shares in positions.items():
            px = close_idx.get(sym, {}).get(date_str)
            if px:
                val += shares * px
        daily_values.append({"date": date_str, "value": round(val, 2)})

    if not daily_values:
        return {}

    # Add return_pct
    iv = daily_values[0]["value"]
    for dv in daily_values:
        dv["return_pct"] = round((dv["value"] / iv - 1) * 100, 4)

    from app.backtest.metrics import compute_metrics
    metrics = compute_metrics(daily_values, trades)
    metrics["total_trades"] = len(trades)
    metrics["final_selection"] = current_selection
    metrics["daily_values"] = daily_values[-5:]   # last 5 for log
    return metrics


# ─────────────────────────────────────────────
# Objective score
# ─────────────────────────────────────────────

def objective(metrics: dict, cfg: dict) -> float:
    """Single scalar from metrics. Higher = better."""
    if not metrics:
        return -999.0
    formula = cfg["objective"]["score_formula"]
    sharpe         = metrics.get("sharpe_ratio", 0.0)
    annualized_return = metrics.get("annualized_return", 0.0)
    max_drawdown   = metrics.get("max_drawdown", -1.0)
    # eval in restricted namespace
    try:
        score = float(eval(formula, {"__builtins__": {}}, {   # noqa: S307
            "sharpe_ratio": sharpe,
            "annualized_return": annualized_return,
            "max_drawdown": max_drawdown,
            "abs": abs,
        }))
    except Exception as e:
        print(f"  WARNING: objective formula eval failed ({e}), using sharpe")
        score = sharpe
    return score


def check_constraints(metrics: dict, cfg: dict) -> tuple[bool, str]:
    c = cfg["objective"]["constraints"]
    mdd = metrics.get("max_drawdown", -1.0)
    ann = metrics.get("annualized_return", 0.0)
    if mdd < c["max_drawdown_floor"]:
        return False, f"max_drawdown {mdd:.1%} < floor {c['max_drawdown_floor']:.1%}"
    if ann < c["min_annualized_return"]:
        return False, f"annualized_return {ann:.1%} < min {c['min_annualized_return']:.1%}"
    return True, "ok"


# ─────────────────────────────────────────────
# History helpers
# ─────────────────────────────────────────────

def load_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    records = []
    with open(HISTORY_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def best_score_so_far(history: list[dict]) -> float:
    if not history:
        return -999.0
    return max(r.get("objective_score", -999.0) for r in history)


def append_history(record: dict) -> None:
    with open(HISTORY_FILE, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _update_loop_log(record)


LOG_FILE = SCRIPTS_DIR / "loop_log.md"


def _update_loop_log(record: dict) -> None:
    """Append a human-readable row to loop_log.md so Claude never loses context."""
    history = load_history()
    best = max((r.get("objective_score", -999) for r in history), default=-999)
    best_run = next(
        (r for r in reversed(history) if r.get("objective_score", -999) == best), {}
    )

    m = record["metrics"]
    cs = record["config_snapshot"]
    decision = "✅ COMMIT" if record["improved"] and record["constraints_passed"] else "❌ REVERT"

    row = (
        f"| {record['run_id']} "
        f"| {m['annualized_return']:+.1%} "
        f"| {m['max_drawdown']:.1%} "
        f"| {m['sharpe_ratio']:.3f} "
        f"| {record['objective_score']:.4f} "
        f"| {cs['model_type']} α={cs['hybrid_alpha']} fwd={cs['forward_days']}d "
        f"| {decision} "
        f"| {record['constraints_reason']} |\n"
    )

    if not LOG_FILE.exists():
        header = (
            "# AlphaForge Auto-Research Loop Log\n\n"
            "Each row = one iteration. Revert rows show what NOT to try again.\n\n"
            "## What works best so far\n\n"
            "*(updated automatically)*\n\n"
            "## All runs\n\n"
            "| run_id | ann_ret | max_dd | sharpe | score "
            "| config | decision | note |\n"
            "|--------|---------|--------|--------|-------"
            "|--------|----------|------|\n"
        )
        with open(LOG_FILE, "w") as f:
            f.write(header)

    # Update "best so far" section
    content = LOG_FILE.read_text()
    best_block = (
        "## What works best so far\n\n"
        f"- **Score**: {best:.4f}\n"
        f"- **Run**: {best_run.get('run_id', 'N/A')}\n"
        f"- **ann_ret**: {best_run.get('metrics', {}).get('annualized_return', 0):+.1%}\n"
        f"- **max_dd**: {best_run.get('metrics', {}).get('max_drawdown', 0):.1%}\n"
        f"- **sharpe**: {best_run.get('metrics', {}).get('sharpe_ratio', 0):.3f}\n"
        f"- **config**: model={best_run.get('config_snapshot', {}).get('model_type','?')} "
        f"α={best_run.get('config_snapshot', {}).get('hybrid_alpha','?')} "
        f"fwd={best_run.get('config_snapshot', {}).get('forward_days','?')}d "
        f"top_n={best_run.get('config_snapshot', {}).get('top_n','?')}\n"
        f"- **factors**: {json.dumps(best_run.get('config_snapshot', {}).get('factors', {}), ensure_ascii=False)}\n\n"
    )
    # Replace section
    import re
    new_content = re.sub(
        r"## What works best so far\n\n.*?(?=## All runs)",
        best_block,
        content,
        flags=re.DOTALL,
    )
    # Append new row before end
    new_content += row
    LOG_FILE.write_text(new_content)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main() -> int:
    t0 = time.time()
    cfg = load_config()
    run_id = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    print(f"\n{'='*60}")
    print(f"  AlphaForge Loop Runner  [{run_id}]")
    print(f"  Model: {cfg['model']['type']}  alpha={cfg['model']['hybrid_alpha']}")
    print(f"  Factors: {list(cfg['factors'].keys())}")
    print(f"  Backtest: {cfg['backtest']['start_date']} ~ {cfg['backtest']['end_date']}")
    print(f"{'='*60}\n")

    # ── 1. Universe & data ──
    print("► Step 1: Universe & market data")
    universe = get_universe(cfg)
    data_start = cfg["data"]["start_date"]
    data_end   = date.today().strftime("%Y-%m-%d")
    bars = fetch_all(universe, data_start, data_end)

    if len(bars) < 10:
        print("ERROR: insufficient data")
        return 2

    # ── 2. Filter ──
    print("\n► Step 2: Hard filter")
    filtered = hard_filter(list(bars.keys()), bars, cfg)
    print(f"  {len(bars)} → {len(filtered)} passed")

    # ── 2.5 Auto factor mining (if enabled in config) ──
    train_end    = _months_ago(cfg["data"]["train_months_lag"])
    forward_days = cfg["data"]["forward_days"]
    auto_mine    = cfg.get("auto_factor_mining", {}).get("enabled", False)
    top_factors  = cfg.get("auto_factor_mining", {}).get("top_n", 12)

    if auto_mine:
        print(f"\n► Step 2.5: Auto factor mining (top {top_factors} by IC)")
        mined = select_factors_by_ic(filtered[:50], bars, forward_days=forward_days, top_n=top_factors)
        if mined:
            # Override config factors with mined factors
            cfg["factors"] = mined
            print(f"  Selected {len(mined)} factors: {list(mined.keys())}")
        else:
            print("  Mining failed, using config factors")

    factor_names = list(cfg["factors"].keys())

    # ── 3. Train ──
    print("\n► Step 3: Train ML model")
    print(f"  Training data: {data_start} ~ {train_end}  fwd={forward_days}d")

    X, y = build_dataset(filtered, bars, factor_names, train_end, forward_days)
    model = feature_names = None
    if not X.empty:
        print(f"  Samples: {len(X):,}  Features: {X.shape[1]}")
        model = train_model(X, y, cfg)
        feature_names = list(X.columns)
        print("  Training complete")
    else:
        print("  WARNING: empty dataset, factor-only mode")
        feature_names = factor_names

    # ── 4. Backtest ──
    print("\n► Step 4: Monthly-rebalance backtest")
    metrics = run_backtest(
        bars, cfg["factors"], model, feature_names or [],
        cfg["model"]["hybrid_alpha"],
        cfg["selection"]["top_n"],
        cfg,
    )

    if not metrics:
        print("ERROR: backtest produced no results")
        return 2

    elapsed = round(time.time() - t0, 1)

    # ── 5. Evaluate ──
    score = objective(metrics, cfg)
    passed, reason = check_constraints(metrics, cfg)
    history = load_history()
    best    = best_score_so_far(history)
    improved = score > best

    ann  = metrics.get("annualized_return", 0)
    mdd  = metrics.get("max_drawdown", 0)
    sharpe = metrics.get("sharpe_ratio", 0)
    trades = metrics.get("total_trades", 0)

    print(f"\n{'='*60}")
    print(f"  Results [{run_id}]")
    print(f"  Annualized Return : {ann:+.1%}")
    print(f"  Max Drawdown      : {mdd:.1%}")
    print(f"  Sharpe Ratio      : {sharpe:.3f}")
    print(f"  Objective Score   : {score:.4f}  (best so far: {best:.4f})")
    print(f"  Constraints       : {'✅ PASS' if passed else '❌ FAIL'} — {reason}")
    print(f"  Improved          : {'✅ YES' if improved else '❌ NO'}")
    print(f"  Total Trades      : {trades}  |  Elapsed: {elapsed}s")
    print(f"{'='*60}\n")

    # ── 6. Write history ──
    record = {
        "run_id": run_id,
        "timestamp": datetime.utcnow().isoformat(),
        "config_snapshot": {
            "model_type":    cfg["model"]["type"],
            "hybrid_alpha":  cfg["model"]["hybrid_alpha"],
            "hyperparams":   cfg["model"]["hyperparams"],
            "factors":       {k: v for k, v in cfg["factors"].items()},
            "top_n":         cfg["selection"]["top_n"],
            "forward_days":  cfg["data"]["forward_days"],
            "backtest":      cfg["backtest"],
        },
        "metrics": {
            "annualized_return": ann,
            "max_drawdown":      mdd,
            "sharpe_ratio":      sharpe,
            "total_trades":      trades,
            "win_rate":          metrics.get("win_rate", 0),
            "calmar_ratio":      metrics.get("calmar_ratio", 0),
        },
        "objective_score": score,
        "constraints_passed": passed,
        "constraints_reason": reason,
        "improved": improved,
        "elapsed_seconds": elapsed,
        "final_selection": metrics.get("final_selection", []),
    }
    append_history(record)

    # Exit code: 0 = improved (Claude should git commit), 1 = not improved (Claude should revert config)
    return 0 if (improved and passed) else 1


if __name__ == "__main__":
    sys.exit(main())
