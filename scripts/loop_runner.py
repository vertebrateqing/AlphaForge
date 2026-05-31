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

def compute_factor(name: str, bars: pd.DataFrame) -> float | None:
    if len(bars) < 30:
        return None
    c = bars["close"].astype(float).values
    v = bars["volume"].astype(float).values
    h = bars["high"].astype(float).values
    lo = bars["low"].astype(float).values
    try:
        if name == "momentum_20d":
            return float(c[-1] / c[-21] - 1) if len(c) >= 21 else None
        if name == "momentum_5d":
            return float(c[-1] / c[-6] - 1) if len(c) >= 6 else None
        if name == "volatility_20d":
            return float(np.std(np.diff(c[-21:]) / c[-21:-1])) if len(c) >= 21 else None
        if name == "rsi_14":
            if len(c) < 15: return None
            d = np.diff(c[-15:])
            gain = np.mean(np.maximum(d, 0)); loss = np.mean(np.maximum(-d, 0))
            rs = gain / loss if loss > 1e-10 else 100
            return float(100 - 100 / (1 + rs))
        if name == "volume_ratio_5d":
            return float(np.mean(v[-5:]) / np.mean(v[-20:])) if len(v) >= 20 else None
        if name == "bollinger_pct":
            if len(c) < 20: return None
            ma = np.mean(c[-20:]); std = np.std(c[-20:])
            u = ma + 2*std; l = ma - 2*std
            return float(np.clip((c[-1]-l)/(u-l) if (u-l)>1e-10 else 0.5, 0, 1))
        if name == "price_to_ma20":
            return float(c[-1] / np.mean(c[-20:])) if len(c) >= 20 else None
        if name == "high_low_range_5d":
            return float(np.mean((h[-5:]-lo[-5:])/np.maximum(lo[-5:],1e-10))) if len(h) >= 5 else None
        if name == "macd_signal":
            if len(c) < 35: return None
            cs = pd.Series(c)
            macd = cs.ewm(span=12,adjust=False).mean() - cs.ewm(span=26,adjust=False).mean()
            return float(macd.ewm(span=9,adjust=False).mean().iloc[-1])
        if name == "turnover_proxy":
            return float(v[-1] / np.mean(v[-20:])) if len(v) >= 20 else None
    except Exception:
        return None
    return None


def zscore(arr: np.ndarray) -> np.ndarray:
    s = np.std(arr)
    return np.clip((arr - np.mean(arr)) / s, -3, 3) if s > 1e-10 else np.zeros_like(arr)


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
        except ImportError:
            pass
    if mtype in ("xgboost", "lightgbm"):
        try:
            import xgboost as xgb  # type: ignore[import]
            m = xgb.XGBRegressor(verbosity=0, **{k: v for k, v in hp.items()
                                                  if k in ("n_estimators","learning_rate","max_depth","colsample_bytree","subsample")})
            m.fit(Xtr.values, ytr.values, eval_set=[(Xv.values, yv.values)], verbose=False)
            return m
        except ImportError:
            pass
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

    # Index bars by symbol/date for fast lookup
    price_idx: dict[str, dict[str, float]] = {}
    for sym, df in bars.items():
        price_idx[sym] = dict(zip(df["date"].astype(str), df["close"].astype(float)))

    portfolio_value = capital
    cash = capital
    positions: dict[str, float] = {}  # sym -> shares
    pos_cost:  dict[str, float] = {}  # sym -> cost per share

    daily_values: list[dict] = []
    trades: list[dict] = []
    current_selection: list[str] = []

    for date_str in all_dates:
        # Rebalance
        if date_str in rebalance_dates:
            # Determine universe at this date: only stocks with data
            avail = [s for s, px in price_idx.items() if date_str in px]
            filt  = hard_filter(avail, bars, cfg)
            # Use bars up to this date for scoring
            sub_bars = {
                s: bars[s][bars[s]["date"] <= date_str].reset_index(drop=True)
                for s in filt if s in bars
            }
            scores = hybrid_score(filt, sub_bars, factor_cfg, model, feature_names, alpha)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            new_sel = [s for s, _ in ranked[:top_n]]

            # Sell removed positions
            to_sell = [s for s in list(positions) if s not in new_sel]
            for sym in to_sell:
                px = price_idx.get(sym, {}).get(date_str)
                if px and positions.get(sym, 0) > 0:
                    shares = positions[sym]
                    proceeds = shares * px * (1 - slippage) * (1 - commission)
                    pnl = proceeds - pos_cost.get(sym, px) * shares
                    cash += proceeds
                    trades.append({"date": date_str, "symbol": sym, "side": "sell",
                                   "shares": shares, "price": px, "pnl": pnl})
                    del positions[sym]
                    pos_cost.pop(sym, None)

            # Buy new positions
            if new_sel:
                alloc_per = cash * 0.95 / len(new_sel)
                for sym in new_sel:
                    if sym in positions:
                        continue
                    px = price_idx.get(sym, {}).get(date_str)
                    if not px or px <= 0:
                        continue
                    shares = (alloc_per // (px * 100)) * 100
                    if shares <= 0:
                        continue
                    cost = shares * px * (1 + slippage) * (1 + commission)
                    if cost > cash:
                        continue
                    cash -= cost
                    positions[sym] = shares
                    pos_cost[sym] = px
                    trades.append({"date": date_str, "symbol": sym, "side": "buy",
                                   "shares": shares, "price": px, "pnl": 0.0})
            current_selection = new_sel

        # Daily portfolio value
        val = cash
        for sym, shares in positions.items():
            px = price_idx.get(sym, {}).get(date_str)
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

    # ── 3. Train ──
    print("\n► Step 3: Train ML model")
    train_end    = _months_ago(cfg["data"]["train_months_lag"])
    forward_days = cfg["data"]["forward_days"]
    factor_names = list(cfg["factors"].keys())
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
