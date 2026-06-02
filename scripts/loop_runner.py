"""
AlphaForge Auto-Research Loop Runner
=====================================
One complete iteration:
  1. Read config.json
  2. Fetch market data (Sina/AkShare, cached)
  3. Hard-filter  ← backend/app/selection/filter.py   (StockFilter)
  4. Train model  ← backend/app/research/model_trainer.py (ModelTrainer)
  5. Score stocks ← backend/app/selection/scorer.py    (StockScorer)
  6. Select top-N ← backend/app/selection/selector.py  (StockSelector)
  7. Backtest     ← backend/app/backtest/engine.py      (BacktestEngine, T+1 fixed)
  8. Metrics      ← backend/app/backtest/metrics.py     (compute_metrics)
  9. Write loop_history.jsonl + loop_log.md
 10. Exit 0 (improved) or 1 (not improved)

All business logic lives in the backend. This script is only:
  - config.json reading
  - AkShare data fetching + local Parquet cache
  - glue between backend modules
  - history/log writing
  - exit code signalling for Claude's commit/revert decision
"""

from __future__ import annotations

import asyncio
import calendar
import json
import os
import re
import sys
import time
import warnings
from datetime import date, datetime
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

SCRIPTS_DIR = Path(__file__).parent
BACKEND_DIR = SCRIPTS_DIR.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import pandas as pd

CONFIG_FILE  = SCRIPTS_DIR / "config.json"
HISTORY_FILE = SCRIPTS_DIR / "loop_history.jsonl"
LOG_FILE     = SCRIPTS_DIR / "loop_log.md"
CACHE_DIR    = SCRIPTS_DIR / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────

def load_config() -> dict[str, Any]:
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
    """Fetch OHLCV from Sina AkShare, with local Parquet cache."""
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


def get_universe(cfg: dict[str, Any]) -> list[str]:
    import akshare as ak  # type: ignore[import]
    u = cfg["data"]["universe"]
    sym_map = {"csi300": "000300", "csi500": "000905", "csi1000": "000852"}
    if u in sym_map:
        try:
            df = ak.index_stock_cons_weight_csindex(symbol=sym_map[u])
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
        if not (CACHE_DIR / f"{sym}.parquet").exists():
            time.sleep(0.3)
    print(f"  Done: {len(bars)}/{len(universe)} valid", flush=True)
    return bars


# ─────────────────────────────────────────────
# Backend component bootstrap
# ─────────────────────────────────────────────

def build_backend_components(cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Instantiate backend FactorStore, StockFilter, StockScorer.

    Returns (factor_store, stock_filter, stock_scorer).
    ModelTrainer is not used here — we train directly via sklearn/lgbm
    because ModelTrainer requires async+MongoDB. Scoring uses FactorStore only.
    """
    from app.research.factor_store import FactorStore
    from app.selection.filter import StockFilter
    from app.selection.scorer import StockScorer

    # Use with_builtins() for backward compat: the loop runner relies on the
    # 16 built-in pandas factors for scoring and IC mining.
    factor_store  = FactorStore.with_builtins(db=None)

    stock_filter  = StockFilter()
    stock_scorer  = StockScorer(factor_store=factor_store, model_trainer=None)

    return factor_store, stock_filter, stock_scorer


def cfg_to_selection_config(cfg: dict[str, Any]) -> Any:
    """Convert loop config.json → backend SelectionConfig pydantic model."""
    from app.schemas.selection import (
        FactorWeight,
        FilterConfig,
        ScoreConfig,
        SelectionConfig,
    )

    fc = cfg["selection"]["filter"]
    filter_config = FilterConfig(
        exclude_st=fc.get("exclude_st", True),
        exclude_suspended=fc.get("exclude_suspended", True),
        min_price=fc.get("min_price", 5.0),
        max_price=fc.get("max_price", 500.0),
        min_turnover_million=fc.get("min_turnover_million", 3000.0),
        max_recent_return_5d=fc.get("max_recent_return_5d", 0.25),
        min_listing_days=fc.get("min_listing_days", 365),
    )

    factor_weights = [
        FactorWeight(name=name, weight=float(v["weight"]), direction=int(v["direction"]))
        for name, v in cfg["factors"].items()
    ]

    score_config = ScoreConfig(
        mode="factor",          # no live experiment_id in loop; hybrid handled below
        factor_weights=factor_weights,
        hybrid_alpha=cfg["model"].get("hybrid_alpha", 0.5),
    )

    return SelectionConfig(
        filter_config=filter_config,
        score_config=score_config,
        top_n=cfg["selection"]["top_n"],
        weight_scheme=cfg["selection"].get("weight_scheme", "equal"),
    )


# ─────────────────────────────────────────────
# ML training (standalone, no MongoDB)
# ─────────────────────────────────────────────

def build_train_dataset(
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    factor_store: Any,
    factor_names: list[str],
    train_end: str,
    forward_days: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build ML feature matrix using FactorStore.compute_batch()."""
    rows = []
    for sym in symbols:
        df = bars.get(sym)
        if df is None:
            continue
        tdf = df[df["date"] <= train_end].reset_index(drop=True)
        if len(tdf) < 60:
            continue
        closes = tdf["close"].astype(float).values
        fwd = pd.Series(closes).shift(-forward_days) / pd.Series(closes) - 1

        from app.alpha_research.preprocessor import FeaturePipeline  # noqa: PLC0415
        _pipeline = FeaturePipeline.default()
        for i in range(30, len(tdf) - forward_days):
            window = tdf.iloc[max(0, i - 59):i + 1]
            try:
                feat = factor_store.compute_batch(factor_names, window)
                feat = _pipeline.fit_transform(feat)
                last_row = feat.iloc[-1]
                if last_row.isna().sum() > len(factor_names) // 2:
                    continue
            except Exception:
                continue
            lbl = fwd.iloc[i]
            if pd.isna(lbl):
                continue
            row: dict[str, Any] = {"symbol": sym, "label": float(lbl)}
            row.update(last_row.fillna(0).to_dict())
            rows.append(row)

    if not rows:
        return pd.DataFrame(), pd.Series(dtype=float)

    data = pd.DataFrame(rows)
    feat_cols = [c for c in data.columns if c not in ("symbol", "label")]
    return data[feat_cols].fillna(0), data["label"]


def train_model(X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any]) -> Any:
    """Train regressor. Tries lgbm → xgboost → sklearn GBR."""
    hp = cfg["model"]["hyperparams"]
    mtype = cfg["model"]["type"]
    split = int(len(X) * 0.8)
    Xtr, Xv = X.iloc[:split], X.iloc[split:]
    ytr, yv  = y.iloc[:split], y.iloc[split:]

    if mtype == "lightgbm":
        try:
            import lightgbm as lgb  # type: ignore[import]
            m = lgb.LGBMRegressor(verbose=-1, **hp)
            m.fit(Xtr.values, ytr.values,
                  eval_set=[(Xv.values, yv.values)],
                  callbacks=[lgb.early_stopping(20, verbose=False),
                              lgb.log_evaluation(-1)])
            return m
        except (ImportError, OSError) as e:
            print(f"  lightgbm unavailable ({e.__class__.__name__}), trying xgboost…")

    if mtype in ("xgboost", "lightgbm"):
        try:
            import xgboost as xgb  # type: ignore[import]
            m = xgb.XGBRegressor(verbosity=0, **{
                k: v for k, v in hp.items()
                if k in ("n_estimators", "learning_rate", "max_depth",
                         "colsample_bytree", "subsample")
            })
            m.fit(Xtr.values, ytr.values,
                  eval_set=[(Xv.values, yv.values)], verbose=False)
            return m
        except (ImportError, OSError, Exception) as e:
            if any(x in str(e) for x in ("libxgboost", "libomp", "XGBoostError")):
                print(f"  xgboost unavailable ({e.__class__.__name__}), using sklearn GBR…")
            else:
                raise

    from sklearn.ensemble import GradientBoostingRegressor  # type: ignore[import]
    m = GradientBoostingRegressor(
        n_estimators=min(hp.get("n_estimators", 100), 100),
        max_depth=hp.get("max_depth", 4),
        learning_rate=hp.get("learning_rate", 0.05),
    )
    m.fit(Xtr.values, ytr.values)
    return m


def add_ml_scores_to_scorer(
    scorer: Any,
    model: Any,
    feature_names: list[str],
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    factor_store: Any,
    alpha: float,
) -> dict[str, float]:
    """Compute hybrid scores manually: factor_store z-scores + ML predictions.

    We bypass StockScorer._ml_score (which needs async+experiment_id) and
    do the ML inference here directly, then blend.
    """
    from app.schemas.selection import FactorWeight, ScoreConfig

    # Factor scores via StockScorer (pure factor mode)
    from app.schemas.selection import FactorWeight as FW

    factor_cfg = ScoreConfig(mode="factor")  # uses all registered factors
    f_scores = scorer.score(symbols, bars, factor_cfg)

    if model is None or alpha == 0.0:
        return f_scores

    from app.alpha_research.preprocessor import FeaturePipeline  # noqa: PLC0415

    # ML predictions
    ml_raw: dict[str, float] = {}
    for sym in symbols:
        df = bars.get(sym)
        if df is None or len(df) < 30:
            continue
        try:
            # C1 fix: use last 60 bars to match training window size.
            # Training normalises each 60-bar rolling window; using the full
            # history here creates a distribution shift (more data → different
            # median/MAD stats). Limiting to 60 bars keeps statistics consistent.
            window = df.iloc[-60:]
            feat = factor_store.compute_batch(feature_names, window)
            feat = FeaturePipeline.default().fit_transform(feat)
            last_row = feat.iloc[-1].fillna(0).values.reshape(1, -1)
            ml_raw[sym] = float(model.predict(last_row)[0])
        except Exception:
            ml_raw[sym] = 0.0

    # Z-normalise ML scores
    if ml_raw:
        vals = np.array(list(ml_raw.values()))
        mu, sigma = float(np.mean(vals)), float(np.std(vals))
        ml_z = {
            s: float(np.clip((v - mu) / sigma if sigma > 1e-10 else 0.0, -3, 3))
            for s, v in ml_raw.items()
        }
    else:
        ml_z = {s: 0.0 for s in symbols}

    # Blend
    hybrid: dict[str, float] = {}
    for sym in symbols:
        f = f_scores.get(sym, 0.0)
        m = ml_z.get(sym, 0.0)
        hybrid[sym] = float(np.clip(alpha * m + (1 - alpha) * f, -3, 3))
    return hybrid


# ─────────────────────────────────────────────
# Auto factor mining: rank factors by IC via FactorStore
# ─────────────────────────────────────────────

def mine_factors_by_ic(
    symbols: list[str],
    bars: dict[str, pd.DataFrame],
    factor_store: Any,
    forward_days: int = 5,
    top_n: int = 12,
    data_end: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Score all FactorStore factors by cross-sectional IC, return top-N config dict.

    Args:
        data_end: H2 fix — restrict IC computation to dates <= data_end to prevent
            test-period leakage into factor selection. Pass train_end from config.
    """
    from scipy.stats import spearmanr  # type: ignore[import]

    all_factor_names = [f["name"] for f in factor_store.list_factors()]
    print(f"  Mining IC for {len(all_factor_names)} factors…", flush=True)

    # Sample at most 50 symbols and last 252 days for speed
    sample_syms = symbols[:50]
    all_dates: list[str] = sorted({
        d for sym in sample_syms
        for d in (bars.get(sym, pd.DataFrame())["date"].astype(str).tolist() or [])
    })
    # H2 fix: restrict to training period only — test-period dates must not influence
    # factor selection, otherwise factor rankings leak future return information.
    if data_end is not None:
        all_dates = [d for d in all_dates if d <= data_end]
    if len(all_dates) > 252:
        all_dates = all_dates[-252:]

    ic_scores: dict[str, list[float]] = {f: [] for f in all_factor_names}

    for date_str in all_dates[:-forward_days:5]:  # sample every 5th day
        fwd_ret: dict[str, float] = {}
        factor_vals: dict[str, dict[str, float]] = {f: {} for f in all_factor_names}

        for sym in sample_syms:
            df = bars.get(sym)
            if df is None:
                continue
            idx = df.index[df["date"] == date_str].tolist()
            if not idx:
                continue
            i = idx[0]
            if i + forward_days >= len(df):
                continue
            fwd_ret[sym] = float(df.iloc[i + forward_days]["close"] / df.iloc[i]["close"] - 1)
            window = df.iloc[max(0, i - 59):i + 1]
            for fname in all_factor_names:
                try:
                    series = factor_store.compute(fname, window)
                    valid = series.dropna()
                    if not valid.empty:
                        v = float(valid.iloc[-1])
                        if np.isfinite(v):
                            factor_vals[fname][sym] = v
                except Exception:
                    pass

        if len(fwd_ret) < 10:
            continue

        for fname in all_factor_names:
            fv = factor_vals[fname]
            common = [s for s in fv if s in fwd_ret]
            if len(common) < 10:
                continue
            try:
                corr, _ = spearmanr(
                    [fv[s] for s in common],
                    [fwd_ret[s] for s in common],
                )
                if np.isfinite(corr):
                    ic_scores[fname].append(float(corr))
            except Exception:
                pass

    # Rank by |mean IC|
    ranked: list[tuple[str, float]] = []
    for fname, ics in ic_scores.items():
        if len(ics) >= 5:
            mean_ic = float(np.mean(ics))
            ranked.append((fname, mean_ic))

    ranked.sort(key=lambda x: abs(x[1]), reverse=True)

    print("  Top-5 factors by |IC|:", flush=True)
    for fname, ic in ranked[:5]:
        print(f"    {fname:<30} IC={ic:+.4f}", flush=True)

    # Build config-compatible factor dict
    result: dict[str, dict[str, Any]] = {}
    for fname, ic in ranked[:top_n]:
        # direction: positive IC → direction=+1, negative IC → direction=-1
        direction = 1 if ic >= 0 else -1
        # weight proportional to |IC|, clamped to [0.3, 3.0]
        weight = round(min(max(abs(ic) * 20, 0.3), 3.0), 2)
        result[fname] = {"weight": weight, "direction": direction}

    return result


# ─────────────────────────────────────────────
# Backtest using backend BacktestEngine (T+1 correct)
# ─────────────────────────────────────────────

def run_backtest(
    bars: dict[str, pd.DataFrame],
    monthly_selections: list[tuple[str, list[str]]],  # [(date_str, [syms])]
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Monthly-rebalance backtest using backend BacktestEngine.

    Instead of running BacktestEngine's strategy-based loop, we inject
    pre-computed monthly selections by wrapping them in a thin strategy.
    """
    from app.backtest.engine import BacktestConfig, BacktestEngine
    from app.strategy.base import BaseStrategy, Signal

    bc = cfg["backtest"]
    top_n = cfg["selection"]["top_n"]

    # Build a lookup: date → selected symbols
    selection_map: dict[str, list[str]] = dict(monthly_selections)

    class SelectionStrategy(BaseStrategy):
        """Thin wrapper that replays pre-computed monthly selections."""

        def __init__(self) -> None:
            self._current: list[str] = []
            self._held: set[str] = set()
            self._last_rebalance: str = ""

        @property
        def name(self) -> str:
            return "_selection_strategy"

        def get_params(self) -> dict[str, Any]:
            return {}

        def on_bar(self, context: Any, bar: Any) -> Signal | None:
            sym  = bar["symbol"] if isinstance(bar, dict) else getattr(bar, "symbol", "")
            date_str = bar["date"]  if isinstance(bar, dict) else getattr(bar, "date", "")

            # Check if today is a rebalance day
            new_sel = selection_map.get(date_str)
            if new_sel is not None and date_str != self._last_rebalance:
                self._current = new_sel
                self._last_rebalance = date_str

            if not self._current:
                return None

            in_selection  = sym in self._current
            currently_held = sym in (context.positions if hasattr(context, "positions") else {})

            weight = 1.0 / max(len(self._current), 1)

            if in_selection and not currently_held:
                return Signal(symbol=sym, side="buy", weight=weight)
            if not in_selection and currently_held:
                return Signal(symbol=sym, side="sell", weight=weight)
            return None

    # Collect all symbols that ever appear in selections
    all_selected = sorted({sym for _, syms in monthly_selections for sym in syms})
    # Only keep bars that are in our selection universe to speed up engine
    subset_bars = {s: bars[s] for s in all_selected if s in bars}

    if not subset_bars:
        return {}

    config = BacktestConfig(
        strategy_name="_selection_strategy",
        strategy_params={},
        universe=list(subset_bars.keys()),
        start_date=bc["start_date"],
        end_date=bc["end_date"],
        initial_capital=float(bc["initial_capital"]),
        commission_rate=float(bc.get("commission_rate", 0.0003)),
        stamp_duty_rate=float(bc.get("stamp_duty_rate", 0.001)),
        slippage=float(bc.get("slippage", 0.001)),
    )

    # Register our ephemeral strategy into the registry
    from app.strategy.registry import StrategyRegistry
    registry = StrategyRegistry()
    try:
        registry.register(SelectionStrategy, strategy_id="_selection_strategy")
    except Exception:
        pass  # already registered

    engine = BacktestEngine(subset_bars)
    result = engine.run(config)

    if result.daily_values:
        iv = result.daily_values[0]["value"]
        for dv in result.daily_values:
            dv["return_pct"] = round((dv["value"] / iv - 1) * 100, 4)

    # Fetch benchmark returns for IR/alpha/beta
    from app.backtest.metrics import compute_metrics, fetch_benchmark_returns
    benchmark_sym = bc.get("benchmark", "sh000300")
    try:
        bench_rets = fetch_benchmark_returns(benchmark_sym, bc["start_date"], bc["end_date"])
    except Exception:
        bench_rets = None

    metrics = compute_metrics(result.daily_values, result.trades, bench_rets)
    metrics["total_trades"] = len(result.trades)
    metrics["final_selection"] = list(result.final_positions.keys())
    return metrics


# ─────────────────────────────────────────────
# Objective & constraints
# ─────────────────────────────────────────────

def objective(metrics: dict[str, Any], cfg: dict[str, Any]) -> float:
    if not metrics:
        return -999.0
    formula = cfg["objective"]["score_formula"]
    try:
        score = float(eval(formula, {"__builtins__": {}}, {  # noqa: S307
            "sharpe_ratio":       metrics.get("sharpe_ratio", 0.0),
            "annualized_return":  metrics.get("annualized_return", 0.0),
            "max_drawdown":       metrics.get("max_drawdown", -1.0),
            "abs": abs,
        }))
    except Exception:
        score = metrics.get("sharpe_ratio", 0.0)
    return score


def check_constraints(metrics: dict[str, Any], cfg: dict[str, Any]) -> tuple[bool, str]:
    c   = cfg["objective"]["constraints"]
    mdd = metrics.get("max_drawdown", -1.0)
    ann = metrics.get("annualized_return", 0.0)
    if mdd < c["max_drawdown_floor"]:
        return False, f"max_drawdown {mdd:.1%} < floor {c['max_drawdown_floor']:.1%}"
    if ann < c["min_annualized_return"]:
        return False, f"annualized_return {ann:.1%} < min {c['min_annualized_return']:.1%}"
    return True, "ok"


# ─────────────────────────────────────────────
# History + loop_log.md
# ─────────────────────────────────────────────

def load_history() -> list[dict[str, Any]]:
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


def best_score_so_far(history: list[dict[str, Any]]) -> float:
    if not history:
        return -999.0
    return max(r.get("objective_score", -999.0) for r in history)


def append_history(record: dict[str, Any]) -> None:
    with open(HISTORY_FILE, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _update_loop_log(record)


def _update_loop_log(record: dict[str, Any]) -> None:
    history = load_history()
    best = max((r.get("objective_score", -999) for r in history), default=-999)
    best_run = next(
        (r for r in reversed(history) if r.get("objective_score", -999) == best), {}
    )

    m  = record["metrics"]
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
    new_content = re.sub(
        r"## What works best so far\n\n.*?(?=## All runs)",
        best_block,
        content,
        flags=re.DOTALL,
    )
    new_content += row
    LOG_FILE.write_text(new_content)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main() -> int:
    t0 = time.time()
    cfg    = load_config()
    run_id = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    print(f"\n{'='*60}")
    print(f"  AlphaForge Loop Runner  [{run_id}]")
    print(f"  Backend modules: FactorStore · StockFilter · StockScorer")
    print(f"                   StockSelector · BacktestEngine (T+1)")
    print(f"  Model: {cfg['model']['type']}  α={cfg['model']['hybrid_alpha']}")
    print(f"  Factors ({len(cfg['factors'])}): {list(cfg['factors'].keys())}")
    print(f"  Backtest: {cfg['backtest']['start_date']} ~ {cfg['backtest']['end_date']}")
    print(f"{'='*60}\n")

    # ── 1. Universe & data ──────────────────────────────────────────────
    print("► Step 1: Universe & market data")
    universe  = get_universe(cfg)
    data_start = cfg["data"]["start_date"]
    data_end   = date.today().strftime("%Y-%m-%d")
    bars = fetch_all(universe, data_start, data_end)
    if len(bars) < 10:
        print("ERROR: insufficient data")
        return 2

    # ── 2. Bootstrap backend components ─────────────────────────────────
    print("\n► Step 2: Bootstrap backend components")
    factor_store, stock_filter, stock_scorer = build_backend_components(cfg)
    selection_config = cfg_to_selection_config(cfg)
    from app.selection.selector import StockSelector
    selector = StockSelector(filter_=stock_filter, scorer=stock_scorer)
    print(f"  FactorStore built-ins: {len(factor_store.list_factors())} factors")

    # ── 2.5 Auto factor mining (optional) ───────────────────────────────
    train_end    = _months_ago(cfg["data"]["train_months_lag"])
    forward_days = cfg["data"]["forward_days"]
    auto_mine    = cfg.get("auto_factor_mining", {}).get("enabled", False)
    top_factors  = cfg.get("auto_factor_mining", {}).get("top_n", 12)

    if auto_mine:
        print(f"\n► Step 2.5: Auto factor mining (top {top_factors} by IC) via FactorStore")
        filtered_for_mining = stock_filter.filter(
            list(bars.keys()), bars, selection_config.filter_config
        )
        # H2 fix: pass train_end so IC mining is restricted to training period.
        mined = mine_factors_by_ic(
            filtered_for_mining, bars, factor_store,
            forward_days=forward_days, top_n=top_factors,
            data_end=train_end,
        )
        if mined:
            cfg["factors"] = mined
            selection_config = cfg_to_selection_config(cfg)
            print(f"  Selected {len(mined)} factors by IC")

    factor_names = list(cfg["factors"].keys())

    # ── 3. Train ML model ───────────────────────────────────────────────
    print("\n► Step 3: Train ML model (FactorStore features)")
    print(f"  Training data: {data_start} ~ {train_end}  fwd={forward_days}d")

    filtered_syms = stock_filter.filter(list(bars.keys()), bars, selection_config.filter_config)
    X, y = build_train_dataset(
        filtered_syms, bars, factor_store, factor_names, train_end, forward_days
    )
    model = None
    if not X.empty:
        print(f"  Samples: {len(X):,}  Features: {X.shape[1]}")
        model = train_model(X, y, cfg)
        print("  Training complete")
    else:
        print("  WARNING: empty dataset, factor-only scoring")

    # ── 4. Pre-compute monthly selections ───────────────────────────────
    print("\n► Step 4: Pre-compute monthly selections via StockSelector")

    # Build sorted date list in backtest window
    bc_start, bc_end = cfg["backtest"]["start_date"], cfg["backtest"]["end_date"]
    all_dates: list[str] = sorted({
        d for df in bars.values()
        for d in df["date"].astype(str).tolist()
        if bc_start <= d <= bc_end
    })

    # Monthly rebalance = first trading day of each month
    rebalance_dates: set[str] = set()
    prev_month = ""
    for d in all_dates:
        m = d[:7]
        if m != prev_month:
            rebalance_dates.add(d)
            prev_month = m

    monthly_selections: list[tuple[str, list[str]]] = []
    alpha = cfg["model"]["hybrid_alpha"]

    for date_str in sorted(rebalance_dates):
        # Only use data up to this date (no lookahead)
        sub_bars = {
            s: bars[s][bars[s]["date"] <= date_str].reset_index(drop=True)
            for s in bars
        }
        # Hybrid score using factor_store + model
        avail = [s for s in sub_bars if len(sub_bars[s]) >= 30]
        scores = add_ml_scores_to_scorer(
            stock_scorer, model, factor_names, avail, sub_bars, factor_store, alpha
        )
        # Apply hard filter
        filtered = stock_filter.filter(avail, sub_bars, selection_config.filter_config)
        ranked = sorted(
            [(s, scores.get(s, 0.0)) for s in filtered],
            key=lambda x: x[1], reverse=True,
        )
        top_syms = [s for s, _ in ranked[:cfg["selection"]["top_n"]]]
        if top_syms:
            monthly_selections.append((date_str, top_syms))

    print(f"  {len(monthly_selections)} rebalance dates computed")

    # ── 5. Backtest via BacktestEngine ──────────────────────────────────
    print("\n► Step 5: Backtest via BacktestEngine (T+1)")
    metrics = run_backtest(bars, monthly_selections, cfg)

    if not metrics:
        print("ERROR: backtest produced no results")
        return 2

    elapsed = round(time.time() - t0, 1)

    # ── 6. Evaluate ─────────────────────────────────────────────────────
    score = objective(metrics, cfg)
    passed, reason = check_constraints(metrics, cfg)
    history  = load_history()
    best     = best_score_so_far(history)
    improved = score > best

    ann    = metrics.get("annualized_return", 0)
    mdd    = metrics.get("max_drawdown", 0)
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

    record: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": datetime.utcnow().isoformat(),
        "config_snapshot": {
            "model_type":   cfg["model"]["type"],
            "hybrid_alpha": cfg["model"]["hybrid_alpha"],
            "hyperparams":  cfg["model"]["hyperparams"],
            "factors":      {k: v for k, v in cfg["factors"].items()},
            "top_n":        cfg["selection"]["top_n"],
            "forward_days": cfg["data"]["forward_days"],
            "backtest":     cfg["backtest"],
        },
        "metrics": {
            "annualized_return": ann,
            "max_drawdown":      mdd,
            "sharpe_ratio":      sharpe,
            "total_trades":      trades,
            "win_rate":          metrics.get("win_rate", 0),
            "calmar_ratio":      metrics.get("calmar_ratio", 0),
        },
        "objective_score":    score,
        "constraints_passed": passed,
        "constraints_reason": reason,
        "improved":           improved,
        "elapsed_seconds":    elapsed,
        "final_selection":    metrics.get("final_selection", []),
    }
    append_history(record)

    return 0 if (improved and passed) else 1


if __name__ == "__main__":
    sys.exit(main())
