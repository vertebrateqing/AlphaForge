"""Shared utilities for the quant_research pipeline.

This module provides building blocks used by walk_forward.py:
  - Logging helpers (_log, _section, _step)
  - DataHandler factory (_build_handler)
  - Model parameter helpers (_clean_model_params, _make_reweighter)
  - Universe resolution (_resolve_universe)
  - Backtest + performance analysis (run_backtest)
  - P1 position cap helper (_effective_topk)
"""

from __future__ import annotations

import json
import logging
import os
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import numpy as np
import pandas as pd

import lightgbm as lgb

from app.quant_research.config import RunConfig
from app.quant_research.reweighter import ExponentialDecayReweighter
from app.quant_research.report import build_report

_REPO_DIR = Path(__file__).parent.parent.parent.parent
_RUNS_DIR  = _REPO_DIR / "runs"

logger = logging.getLogger(__name__)


# ── Logging helpers ───────────────────────────────────────────────────────────

def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _section(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _step(title: str) -> None:
    print()
    print(f"  ▶ {title}")
    print("  " + "-" * 50)


# ── DataHandler factory ───────────────────────────────────────────────────────

def _build_handler(config: RunConfig, learn_proc: list, infer_proc: list):
    """Build the appropriate Qlib DataHandler based on config.factor_source.

    factor_source:
      "alpha158"  — Qlib Alpha158 (158 price/volume features)
      "custom"    — Only config.custom_factor_exprs
      "combined"  — Alpha158 + custom_factor_exprs (auto-falls back to alpha158
                    when custom_factor_exprs is empty)
    """
    from qlib.data.dataset.handler import DataHandlerLP

    alpha158_kwargs = dict(
        instruments="custom",
        start_time=config.train_start,
        end_time=config.test_end,
        fit_start_time=config.train_start,
        fit_end_time=config.train_end,
        learn_processors=learn_proc,
        infer_processors=infer_proc,
    )
    # DataHandlerLP does NOT accept fit_start_time/fit_end_time (those are Alpha158-only).
    # The processors we use (CSRankNorm, Fillna, ProcessInf) are cross-sectional —
    # they normalise each date's cross-section independently, so there is no time-series
    # data leakage even without restricting fit scope to the train window.
    dlp_kwargs = dict(
        instruments="custom",
        start_time=config.train_start,
        end_time=config.test_end,
        learn_processors=learn_proc,
        infer_processors=infer_proc,
    )

    if config.factor_source == "alpha158":
        from qlib.contrib.data.handler import Alpha158
        return Alpha158(**alpha158_kwargs, label=[config.label_expr])

    if config.factor_source in ("custom", "combined"):
        if not config.custom_factor_exprs:
            if config.factor_source == "combined":
                # 因子库尚空时自动降级到纯 Alpha158
                logger.warning("combined: custom_factor_exprs 为空，自动降级到 alpha158")
                from qlib.contrib.data.handler import Alpha158
                return Alpha158(**alpha158_kwargs, label=[config.label_expr])
            raise ValueError(
                "factor_source='custom' requires non-empty custom_factor_exprs."
            )

        if config.factor_source == "custom":
            exprs = list(config.custom_factor_exprs)
            names = [f"F{i:03d}" for i in range(len(exprs))]
        else:
            from qlib.contrib.data.handler import Alpha158 as _A158
            # Use a minimal date range just to fetch feature names — no data loaded
            _a = _A158(instruments="custom",
                       start_time=config.train_start, end_time=config.train_end)
            a158_exprs = list(_a.get_feature_config()[0])
            a158_names = list(_a.get_feature_config()[1])
            custom_exprs = list(config.custom_factor_exprs)
            custom_names = [f"CF{i:03d}" for i in range(len(custom_exprs))]
            exprs = a158_exprs + custom_exprs
            names = a158_names + custom_names

        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": {
                    "feature": (exprs, names),
                    "label":   ([config.label_expr], ["label"]),
                },
                "freq": "day",
            },
        }
        return DataHandlerLP(**dlp_kwargs, data_loader=data_loader)

    raise ValueError(
        f"Unknown factor_source='{config.factor_source}'. "
        "Valid values: 'alpha158', 'custom', 'combined'."
    )


# ── Model parameter helpers ───────────────────────────────────────────────────

def _clean_model_params(params: dict) -> dict:
    """Strip None-valued keys — LightGBM rejects None for numeric params."""
    return {k: v for k, v in params.items() if v is not None}


def _make_reweighter(
    config: RunConfig, train_end: str
) -> ExponentialDecayReweighter | None:
    """Return reweighter if halflife > 0, else None (equal weights)."""
    halflife = getattr(config, "reweight_halflife_months", 0)
    if halflife and halflife > 0:
        return ExponentialDecayReweighter(train_end=train_end, halflife_months=halflife)
    return None


# ── Convergence-based training callback ──────────────────────────────────────

class TrainConvergenceCallback:
    """Stop when train-MSE improvement over the last `window` rounds < `min_delta`.

    Raises lgb.callback.EarlyStopException when converged so lgb.train() exits
    cleanly.  The booster at that point already contains all fitted trees.
    """

    def __init__(self, window: int, min_delta: float, log_period: int) -> None:
        self.window      = window
        self.min_delta   = min_delta
        self.log_period  = log_period
        self.train_losses: list[float] = []
        self.converged_at: int | None  = None

    def __call__(self, env) -> None:
        i  = env.iteration + 1
        tr = next(v for n, _, v, _ in env.evaluation_result_list if n == "train")
        self.train_losses.append(tr)

        if i >= self.window:
            delta    = self.train_losses[-self.window] - tr
            converged = delta < self.min_delta
        else:
            delta    = float("nan")
            converged = False

        if i == 1 or i % self.log_period == 0 or converged:
            flag = "  ← CONVERGED" if converged else ""
            _log(f"    iter={i:5d}  train_mse={tr:.6f}  "
                 f"Δ{self.window}={delta:+.6f}{flag}")

        if converged:
            self.converged_at = i
            raise lgb.callback.EarlyStopException(i - 1, [("train", "l2", tr, False)])


# ── Dataset extractor (raw numpy arrays from Qlib DatasetH) ──────────────────

def _extract_dataset(
    dataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, "pd.Index", "pd.Index"]:
    """Extract (X_train, y_train, X_test, train_index, test_index) from a Qlib DatasetH.

    Returns train_index (post-mask) so callers can align external features
    (e.g. fundamental data) without re-calling dataset.prepare().

    Uses DK_L (learned/processed) for train and DK_I (inferred) for test so that
    the label CSRankNorm processor is applied to train labels but not to test
    features (labels are unknown at inference time).
    """
    from qlib.data.dataset.handler import DataHandlerLP

    df_tr = dataset.prepare(
        "train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L
    )
    df_te = dataset.prepare(
        "test", col_set=["feature"], data_key=DataHandlerLP.DK_I
    )

    X_tr = df_tr["feature"].values.astype(np.float32)
    y_tr = df_tr["label"].squeeze().values.astype(np.float32)
    X_te = df_te["feature"].values.astype(np.float32)

    mask = ~np.isnan(y_tr) & np.isfinite(X_tr).all(axis=1)
    return X_tr[mask], y_tr[mask], X_te, df_tr.index[mask], df_te.index


def _effective_topk(config: RunConfig) -> int:
    """Enforce P1 position cap: topk must be >= ceil(1/max_single_position)."""
    topk = config.topk
    if config.max_single_position > 0:
        min_topk = int(np.ceil(1.0 / config.max_single_position))
        if topk < min_topk:
            _log(f"  P1 仓位上限: topk {topk} → {min_topk} "
                 f"(满足单股 ≤ {config.max_single_position:.0%} 约束)")
            return min_topk
    return topk


# ── Universe resolution ───────────────────────────────────────────────────────

_DEFAULT_UNIVERSE = [
    "600519", "000001", "000858", "601318", "600036",
    "600900", "601166", "600276", "000651", "002415",
    "601888", "000333", "002594", "600309", "601012",
    "000568", "002714", "600406", "603259", "601601",
]


def _resolve_universe(config: RunConfig) -> list[str]:
    """Return list of 6-digit A-share codes for the configured universe."""
    if config.universe_codes and len(config.universe_codes) >= 10:
        _log(f"  股票池来自配置缓存: {len(config.universe_codes)} 只")
        return config.universe_codes

    if config.universe == "csi300":
        _log("  正在从 AkShare 获取沪深300成分股...")
        import akshare as ak
        try:
            df300 = ak.index_stock_cons_weight_csindex(symbol="000300")
            codes = df300["成分券代码"].astype(str).str.zfill(6).tolist()
            _log(f"  CSI300: {len(codes)} 只（实时获取）")
            _log("  [H1] 幸存者偏差：使用今日CSI300成分，历史回测不含已退市/已调出股票")
            config.universe_codes = codes
            return codes
        except Exception as e:
            _log(f"  CSI300 获取失败 ({e})，使用默认20只")
            return _DEFAULT_UNIVERSE

    if config.universe == "shanghai_main":
        _log("  正在获取上交所主板A股成分（排除科创板688）...")
        import akshare as ak
        try:
            df_all = ak.stock_info_a_code_name()
            df_all["code"] = df_all["code"].astype(str).str.zfill(6)
            # SH main board: 600xxx / 601xxx / 603xxx / 605xxx
            # Exclude 688xxx (STAR Market/科创板, ±20% limit like ChiNext)
            mask = (
                df_all["code"].str.startswith("6") &
                ~df_all["code"].str.startswith("688")
            )
            codes = df_all[mask]["code"].tolist()
            _log(f"  上交所主板A股: {len(codes)} 只（待过滤ST/新股/低流动性）")
            _log("  [H1] 幸存者偏差：使用今日在市股票，历史回测不含已退市股票")
            config.universe_codes = codes
            return codes
        except Exception as e:
            _log(f"  上交所主板A股获取失败 ({e})，使用默认股票池")
            return _DEFAULT_UNIVERSE

    if config.universe.startswith("["):
        try:
            codes = json.loads(config.universe)
            return [str(c).zfill(6) for c in codes]
        except Exception:
            pass

    return _DEFAULT_UNIVERSE


# ── Backtest + performance analysis ──────────────────────────────────────────

EXCHANGE_KWARGS = {
    "limit_threshold": 0.095,
    "deal_price":      "open",
    "open_cost":       0.0005,
    "close_cost":      0.0010,   # stamp duty reduced 2023-08-28
    "min_cost":        5,
}


def run_backtest(
    config: RunConfig,
    pred: pd.Series,
    output_dir: Path,
) -> dict[str, Any]:
    """Run qlib_backtest, compute metrics, save report + metrics.json.

    Returns the public metrics dict.
    """
    from qlib.backtest import backtest as qlib_backtest

    effective_topk = _effective_topk(config)

    _section("回测 — 组合回测（TopkDropoutStrategy + qlib_backtest）")
    _log(f"  回测期间  : {config.test_start} ~ {config.test_end}")
    _log(f"  初始资金  : {config.account:,} 元")
    _log(f"  持仓上限  : Top {effective_topk} 只")
    _log(f"  每期换出  : 最多 {config.n_drop} 只")
    _log(f"  成交价格  : 次日开盘价（T+1）")

    t1 = time.time()
    try:
        portfolio_metric_dict, _indicator_dict = qlib_backtest(
            executor={
                "class":       "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
            },
            strategy={
                "class":       "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy.signal_strategy",
                "kwargs": {
                    "signal": pred,
                    "topk":   effective_topk,
                    "n_drop": config.n_drop,
                },
            },
            start_time=config.test_start,
            end_time=config.test_end,
            account=config.account,
            benchmark=config.benchmark,
            exchange_kwargs=EXCHANGE_KWARGS,
        )
    except Exception as exc:
        raise RuntimeError(f"qlib_backtest failed: {exc}") from exc

    _log(f"  回测完成  耗时 {time.time()-t1:.1f}s")

    pmd_1day = portfolio_metric_dict["1day"]
    port_df  = pmd_1day[0] if isinstance(pmd_1day, tuple) else pmd_1day

    _log(f"  模拟交易天数: {len(port_df)} 天")
    _log(f"  最终账户价值: {port_df['account'].iloc[-1]:,.0f} 元")

    # ── Performance metrics ───────────────────────────────────────────────
    _section("绩效分析")

    excess    = port_df["return"] - port_df["bench"]
    strat_cr  = (1 + port_df["return"]).cumprod()
    bench_cr  = (1 + port_df["bench"]).cumprod()
    ann_ret   = float(port_df["return"].mean()) * 252
    ret_vol   = float(port_df["return"].std())  * (252 ** 0.5)
    sharpe    = ann_ret / ret_vol if ret_vol > 1e-10 else 0.0
    mdd       = float(((strat_cr - strat_cr.cummax()) / strat_cr.cummax()).min())
    ann_exc   = float(excess.mean()) * 252
    exc_vol   = float(excess.std())  * (252 ** 0.5)
    ir        = ann_exc / exc_vol if exc_vol > 1e-10 else 0.0
    win_rate  = float((port_df["return"] > port_df["bench"]).mean())
    ann_bench = float(port_df["bench"].mean()) * 252
    cum_val   = float(config.account) * strat_cr.iloc[-1]

    _log(f"  策略累计收益: {strat_cr.iloc[-1] - 1:+.2%}")
    _log(f"  基准累计收益: {bench_cr.iloc[-1] - 1:+.2%}")
    _log(f"  {'年化收益率（策略）':<28} {ann_ret:>+10.2%}")
    _log(f"  {'年化收益率（基准）':<28} {ann_bench:>+10.2%}")
    _log(f"  {'年化波动率':<30} {ret_vol:>10.2%}")
    _log(f"  {'最大回撤':<30} {mdd:>10.2%}")
    _log(f"  {'夏普比率':<30} {sharpe:>10.3f}")
    _log(f"  {'年化超额收益':<30} {ann_exc:>+10.2%}")
    _log(f"  {'信息比率（IR）':<29} {ir:>10.3f}")
    _log(f"  {'日胜率（策略>基准）':<28} {win_rate:>10.1%}")

    # ── Yearly metrics ────────────────────────────────────────────────────
    _section("年度绩效分析")
    yearly_data = _compute_yearly_metrics(port_df, config.account)
    for y in yearly_data:
        _log(f"  {y['year']}  策略={y['ret']:+.2%}  基准={y['bench']:+.2%}  "
             f"超额={y['excess']:+.2%}  MDD={y['mdd']:.2%}  Sharpe={y['sharpe']:.3f}")

    # ── Trade reconstruction ──────────────────────────────────────────────
    _section("交易记录重建")
    from app.quant_research.data import get_stock_names
    universe_syms = pred.index.get_level_values("instrument").unique().tolist()
    raw_codes     = [s[2:] if s[:2] in ("SH", "SZ") else s for s in universe_syms]
    stock_names   = get_stock_names(raw_codes)
    # Re-key to Qlib format for lookup inside _reconstruct_trades
    stock_names_qlib = {f"{'SH' if c.startswith(('6','9')) else 'SZ'}{c}": n
                        for c, n in stock_names.items()}

    trade_records = _reconstruct_trades(
        pred=pred,
        topk=effective_topk,
        n_drop=config.n_drop,
        account=config.account,
        open_cost=EXCHANGE_KWARGS["open_cost"],
        close_cost=EXCHANGE_KWARGS["close_cost"],
        min_cost=EXCHANGE_KWARGS["min_cost"],
        stock_names=stock_names_qlib,
    )
    _log(f"  重建交易记录: {len(trade_records)} 笔")

    # ── Per-month detailed log (returns + top-50 trades) ─────────────────
    _section("逐月绩效与交易明细")
    from app.quant_research.report import _compute_monthly as _cm
    monthly_data = _cm(port_df, config.account)

    # Group trades by year-month (YYYY-MM)
    from collections import defaultdict as _dd
    trades_by_month: dict = _dd(list)
    for t in trade_records:
        ym = t["date"][:7]  # "YYYY-MM"
        trades_by_month[ym].append(t)

    _HDR = f"  {'交易时间':<21}{'代码':<10}{'名称':<10}{'方向':<4}{'价格':>9}{'股数':>8}{'手续费':>9}{'现金':>14}{'持仓数':>6}"
    _SEP = "  " + "─" * 91

    for md in monthly_data:
        ym = md["month"]
        _log(
            f"\n  ┌─ {ym}  策略={md['ret']:+.2%}  基准={md['bench']:+.2%}  "
            f"超额={md['excess']:+.2%}  月内MDD={md['mdd']:.2%}  "
            f"月末资产={md['value_end']:,.0f}"
        )
        month_trades = trades_by_month.get(ym, [])[:50]
        if month_trades:
            _log(_HDR)
            _log(_SEP)
            for t in month_trades:
                name = (t["stock_name"] or "")[:8]
                _log(
                    f"  {t['date']:<21}{t['stock_code']:<10}{name:<10}"
                    f"{t['action']:<4}{t['price']:>9.3f}{t['shares']:>8,}"
                    f"{t['commission']:>9.2f}{t['cash']:>14,.0f}{t['n_holdings']:>6}"
                )
        else:
            _log(f"  （本月无交易记录）")

    # ── Report ────────────────────────────────────────────────────────────
    _section("报告生成")

    full_metrics = {
        "annualized_return": ann_ret,
        "sharpe_ratio":      sharpe,
        "max_drawdown":      mdd,
        "information_ratio": ir,
        "win_rate":          win_rate,
        "ann_bench":         ann_bench,
        "ret_vol":           ret_vol,
        "cum_val":           cum_val,
        "information_ratio_numerator": ann_exc,
    }
    report_path = build_report(
        config=config,
        port_df=port_df,
        pred=pred,
        metrics=full_metrics,
        output_dir=output_dir,
        effective_topk=effective_topk,
        yearly_data=yearly_data,
        trade_records=trade_records,
        stock_names=stock_names_qlib,
    )
    _log(f"  报告已保存: {report_path}")

    public_metrics = {
        "annualized_return": ann_ret,
        "sharpe_ratio":      sharpe,
        "max_drawdown":      mdd,
        "information_ratio": ir,
        "win_rate":          win_rate,
        "report_path":       str(report_path),
    }
    _json = json.dumps(public_metrics, indent=2, ensure_ascii=False)
    (output_dir / "metrics.json").write_text(_json, encoding="utf-8")
    (_RUNS_DIR / "current").mkdir(parents=True, exist_ok=True)
    (_RUNS_DIR / "current" / "metrics.json").write_text(_json, encoding="utf-8")

    return public_metrics


# ── Yearly metrics helper ─────────────────────────────────────────────────────

def _compute_yearly_metrics(
    port_df: "pd.DataFrame",
    account: float,
) -> list[dict]:
    """Compute yearly performance breakdown from daily portfolio DataFrame."""
    import pandas as _pd
    pdf = port_df.copy()
    pdf.index = _pd.to_datetime(pdf.index)
    pdf["_year"] = pdf.index.year

    cum_val = float(account)
    result: list[dict] = []

    for year, grp in pdf.groupby("_year"):
        y_ret   = float((1 + grp["return"]).prod() - 1)
        y_bench = float((1 + grp["bench"]).prod() - 1)
        y_vol   = float(grp["return"].std()) * (252 ** 0.5)
        y_ann   = float(grp["return"].mean()) * 252
        y_sharp = y_ann / y_vol if y_vol > 1e-10 else 0.0
        _cum    = (1 + grp["return"]).cumprod()
        y_mdd   = float(((_cum - _cum.cummax()) / _cum.cummax()).min())
        v_start = cum_val
        cum_val *= (1 + y_ret)
        result.append({
            "year":        str(year),
            "ret":         y_ret,
            "bench":       y_bench,
            "excess":      y_ret - y_bench,
            "mdd":         y_mdd,
            "sharpe":      y_sharp,
            "value_start": v_start,
            "value_end":   cum_val,
        })

    return result


# ── Trade reconstruction helper ───────────────────────────────────────────────

def _reconstruct_trades(
    pred: "pd.Series",
    topk: int,
    n_drop: int,
    account: float,
    open_cost: float,
    close_cost: float,
    min_cost: float,
    stock_names: dict[str, str],
) -> list[dict]:
    """Reconstruct per-trade records by replaying TopkDropoutStrategy on pred scores.

    Uses Qlib D.features() to fetch open prices (Qlib must already be initialized).
    Returns a list of trade dicts, one per buy/sell event, in chronological order.
    """
    import pandas as _pd
    try:
        from qlib.data import D
    except ImportError:
        return []

    test_dates = sorted(pred.index.get_level_values("datetime").unique())
    if not test_dates:
        return []

    # Fetch daily open prices for all stocks in pred, covering the full test period
    instruments = pred.index.get_level_values("instrument").unique().tolist()
    start_str = str(test_dates[0].date())
    end_str   = str(test_dates[-1].date())

    try:
        raw_opens = D.features(
            instruments, ["$open"],
            start_time=start_str, end_time=end_str, freq="day",
        )
        if raw_opens is None or raw_opens.empty:
            return []
        # 兼容 Qlib 不同版本返回的列名格式：
        # 标准版返回 "$open"，部分版本返回 ("$open",) 元组列名
        col = raw_opens.columns[0]
        raw_opens = raw_opens[col]  # Series indexed by (datetime, instrument)
    except Exception:
        return []

    def _get_open(dt: "_pd.Timestamp", sym: str) -> float:
        try:
            return float(raw_opens.loc[(dt, sym)])
        except Exception:
            return 0.0

    def _code(qsym: str) -> str:
        return qsym[2:] if qsym[:2] in ("SH", "SZ") else qsym

    portfolio: dict[str, int] = {}   # {qlib_symbol: shares}
    cash = float(account)
    trades: list[dict] = []

    for i, dt in enumerate(test_dates):
        try:
            day_sc = pred.xs(dt, level="datetime").dropna()
        except KeyError:
            continue

        # Execution price comes from the NEXT day's open (T+1); fall back to same-day
        exec_dt = test_dates[i + 1] if i + 1 < len(test_dates) else dt

        ranked = day_sc.sort_values(ascending=False)

        if not portfolio:
            to_sell: list[str] = []
            to_buy: list[str]  = list(ranked.head(topk).index)
        else:
            held = set(portfolio.keys())
            held_sc  = day_sc.reindex(list(held)).dropna()
            to_drop  = set(held_sc.sort_values().head(n_drop).index.tolist())
            kept     = held - to_drop
            cands    = [s for s in ranked.index if s not in kept]
            to_add   = cands[: max(topk - len(kept), 0)]
            to_sell  = list(to_drop)
            to_buy   = to_add

        if not to_sell and not to_buy:
            continue

        # Current total equity (for equal-weight sizing)
        port_value = sum(
            portfolio[s] * _get_open(exec_dt, s) for s in portfolio if _get_open(exec_dt, s) > 0
        )
        total_equity = cash + port_value
        target_per_stock = total_equity / topk if topk > 0 else 0

        # SELLS
        for sym in to_sell:
            if sym not in portfolio:
                continue
            shares = portfolio[sym]
            price  = _get_open(exec_dt, sym)
            if price <= 0:
                continue
            proceeds   = shares * price
            commission = max(proceeds * close_cost, min_cost)
            cash += proceeds - commission
            del portfolio[sym]
            trades.append({
                "date":       exec_dt.strftime("%Y-%m-%d 09:30:00"),
                "stock_code": sym,
                "stock_name": stock_names.get(_code(sym), ""),
                "action":     "卖出",
                "price":      round(price, 3),
                "shares":     shares,
                "commission": round(commission, 2),
                "cash":       round(cash, 2),
                "n_holdings": len(portfolio),
            })

        # BUYS
        for sym in to_buy:
            price = _get_open(exec_dt, sym)
            if price <= 0:
                continue
            shares = int(target_per_stock / price / 100) * 100
            if shares <= 0:
                shares = 100
            cost       = shares * price
            commission = max(cost * open_cost, min_cost)
            total_cost = cost + commission
            if total_cost > cash:
                affordable = int(cash / (price * (1 + open_cost)) / 100) * 100
                if affordable <= 0:
                    continue
                shares     = affordable
                cost       = shares * price
                commission = max(cost * open_cost, min_cost)
                total_cost = cost + commission
            cash -= total_cost
            portfolio[sym] = shares
            trades.append({
                "date":       exec_dt.strftime("%Y-%m-%d 09:30:00"),
                "stock_code": sym,
                "stock_name": stock_names.get(_code(sym), ""),
                "action":     "买入",
                "price":      round(price, 3),
                "shares":     shares,
                "commission": round(commission, 2),
                "cash":       round(cash, 2),
                "n_holdings": len(portfolio),
            })

    return trades
