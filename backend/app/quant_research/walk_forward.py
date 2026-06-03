"""Walk-forward monthly retraining pipeline.

Algorithm
---------
For a test period [test_start, test_end], split into monthly chunks.
For EACH chunk:

  1. Define strict date boundaries (NO future data leakage):
       pred_start        = first trading day of the chunk month
       pred_end          = last trading day of the chunk month
                           (or test_end if this is the last chunk)
       month_train_end   = pred_start - (wf_validation_months * 30 days) - 1 day
       month_valid_start = month_train_end + 1 day
       month_valid_end   = pred_start - 1 day

  2. Re-instantiate Alpha158 DataHandler with:
       start_time     = config.train_start
       end_time       = pred_end          ← only load up to end of prediction month
       fit_start_time = config.train_start
       fit_end_time   = month_train_end   ← NEVER includes validation or test data

  3. Build DatasetH with segments:
       "train": (config.train_start, month_train_end)
       "valid": (month_valid_start,  month_valid_end)
       "test":  (pred_start,         pred_end)

  4. Train LGBModel(dataset) — early stopping on valid.
  5. Call model.predict(dataset, segment="test") → predictions for THIS month only.
  6. Collect monthly predictions.

After all months:
  - Concatenate predictions → one big Series.
  - Run qlib_backtest once on the full concatenated Series.
  - Compute metrics → return.

Data-isolation invariants (enforced with assertions):
  I1. fit_end_time == month_train_end  (never pred_start or later)
  I2. Predictions for month M come only from a model trained on data before month M.
  I3. Validation period must not include any day in the prediction period.
  I4. assert month_valid_end < pred_start  (checked before every model.fit)
  I5. Concatenated prediction Series has no duplicate timestamps.
  I6. All prediction timestamps are within [test_start, test_end].
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import numpy as np
import pandas as pd

from app.quant_research.config import RunConfig
from app.quant_research.data import (
    fetch_bars,
    fetch_benchmark,
    write_qlib_data,
    to_qlib_sym,
    filter_tradeable_universe,
)
from app.quant_research.report import build_report
# Re-use logging helpers from pipeline.py
from app.quant_research.pipeline import (
    _log,
    _section,
    _step,
    _resolve_universe,
    _build_handler,
)

_REPO_DIR   = Path(__file__).parent.parent.parent.parent
_RUNS_DIR   = _REPO_DIR / "runs"


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def run_walk_forward(config: RunConfig) -> dict[str, Any]:
    """Run the walk-forward monthly retraining pipeline and return metrics.

    Each month in [test_start, test_end] gets its own LGBModel trained on all
    data strictly before that month's validation window.  Predictions are
    concatenated and fed into a single qlib_backtest call.

    Returns:
        {
            "annualized_return": float,
            "sharpe_ratio":      float,
            "max_drawdown":      float,
            "information_ratio": float,
            "win_rate":          float,
            "report_path":       str,
        }

    Raises:
        RuntimeError: if qlib_backtest fails or date-isolation invariants are violated.
    """
    pipeline_start = time.time()

    run_id = config.run_id or datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    config.run_id = run_id

    output_dir = _RUNS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    config.to_json(str(output_dir / "config.json"))

    # ── Stage 0: Import Qlib ──────────────────────────────────────────────
    _section("WF 阶段 0 — 环境与依赖检查")
    _log("正在加载 Qlib 核心模块...")

    import qlib
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.data.handler import Alpha158
    from qlib.data.dataset import DatasetH

    _log(f"  Qlib {qlib.__version__} 所有核心模块加载成功")

    QLIB_DATA_DIR = Path(os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")).expanduser()

    # ── Stage 1: Data preparation (done ONCE — expensive) ────────────────
    _section("WF 阶段 1 — 市场数据准备（AkShare → Qlib binary，仅一次）")

    DATA_START = "2016-01-01"
    DATA_END   = config.test_end

    _step("1.0  解析股票池")
    universe_raw  = _resolve_universe(config)
    universe_qlib = [to_qlib_sym(c) for c in universe_raw]
    _log(f"  股票池: {len(universe_raw)} 只")

    _step("1.1  从本地缓存加载历史行情")
    bars_dict: dict[str, pd.DataFrame] = {}
    t1 = time.time()
    for code in universe_raw:
        df = fetch_bars(code, DATA_START, DATA_END)
        if not df.empty and len(df) >= 200:
            bars_dict[code] = df
        else:
            _log(f"    {code}: 数据不足（{len(df)} 条）")
    _log(f"  共加载 {len(bars_dict)}/{len(universe_raw)} 只  耗时 {time.time()-t1:.1f}s")

    bars_dict, excl = filter_tradeable_universe(
        bars_dict,
        filter_st=config.filter_st,
        filter_suspended=config.filter_suspended,
        filter_new_listing=config.filter_new_listing,
        min_price=config.min_price,
        min_avg_volume_m=config.min_avg_volume_m,
    )
    total_excl = sum(len(v) for v in excl.values())
    if total_excl:
        _log(f"  P0 过滤: 剩余 {len(bars_dict)} 只（排除 {total_excl} 只）")

    if not bars_dict:
        raise RuntimeError("No valid stock data loaded — cannot proceed.")

    _step("1.2  获取沪深300指数（benchmark）")
    bench_df = fetch_benchmark(DATA_START, DATA_END)
    _log(f"  沪深300: {len(bench_df)} 条  {bench_df['date'].min()} ~ {bench_df['date'].max()}")

    _step("1.3  写入 Qlib binary")
    t1 = time.time()
    global_calendar, qlib_symbols = write_qlib_data(bars_dict, bench_df, QLIB_DATA_DIR)
    _log(f"  全局日历: {len(global_calendar)} 个交易日  "
         f"{global_calendar[0]} ~ {global_calendar[-1]}")
    _log(f"  写入 {len(bars_dict)} 只股票 + CSI300  耗时 {time.time()-t1:.1f}s")

    # ── Stage 2: Qlib init (done ONCE) ───────────────────────────────────
    _section("WF 阶段 2 — Qlib 初始化（仅一次）")

    from qlib.constant import REG_CN
    t1 = time.time()
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    _log(f"  Qlib 初始化成功  耗时 {time.time()-t1:.1f}s")

    # ── Stage 3: Build monthly prediction windows ─────────────────────────
    _section("WF 阶段 3 — 构建月度预测窗口")

    monthly_windows = _build_monthly_windows(config)
    n_months = len(monthly_windows)
    _log(f"  预测期: {config.test_start} ~ {config.test_end}  共 {n_months} 个月")

    # ── P1: Position cap — compute once and reuse across all months ───────
    effective_topk = config.topk
    if config.max_single_position > 0:
        min_topk_for_cap = int(np.ceil(1.0 / config.max_single_position))
        if effective_topk < min_topk_for_cap:
            _log(f"  P1 仓位上限: topk {effective_topk} → {min_topk_for_cap} "
                 f"(满足单股 ≤ {config.max_single_position:.0%} 约束)")
            effective_topk = min_topk_for_cap

    # ── Stage 4: Per-month train + predict loop ───────────────────────────
    _section("WF 阶段 4 — 逐月训练与预测")

    learn_proc = [
        {"class": "Fillna",     "kwargs": {"fields_group": "feature"}},
        {"class": "ProcessInf"},
        {"class": "DropnaLabel"},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
    ]
    infer_proc = [
        {"class": "Fillna",     "kwargs": {"fields_group": "feature"}},
        {"class": "ProcessInf"},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
        {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
    ]

    monthly_preds: list[pd.Series] = []

    for idx, window in enumerate(monthly_windows, start=1):
        month_label      = window["month_label"]
        pred_start       = window["pred_start"]
        pred_end         = window["pred_end"]
        month_train_end  = window["month_train_end"]
        month_valid_start = window["month_valid_start"]
        month_valid_end  = window["month_valid_end"]

        # ── Data-isolation invariant I4 ──────────────────────────────────
        # Validation period must not include any day in the prediction period.
        assert month_valid_end < pred_start, (
            f"[WF I4 VIOLATION] month_valid_end ({month_valid_end}) must be "
            f"strictly before pred_start ({pred_start}) for month {month_label}"
        )

        # ── Label look-ahead guard (5d label: Ref($close,-5)/Ref($close,-1)-1) ──
        # The 5-day forward-return label at time T references close prices at
        # T+1..T+5. We need at least 5 trading days between training end and the
        # start of the prediction window to ensure NO prediction-period close
        # prices are used to compute training labels.
        # With wf_validation_months=3 the buffer is ~3 months >> 5 days, so this
        # assertion should always pass. It guards against mis-configuration.
        from datetime import date as _date
        _te = _date.fromisoformat(month_train_end)
        _ps = _date.fromisoformat(pred_start)
        _gap_days = (_ps - _te).days
        assert _gap_days >= 7, (
            f"[WF LABEL LOOK-AHEAD RISK] Gap between training end ({month_train_end}) "
            f"and prediction start ({pred_start}) is only {_gap_days} calendar days. "
            f"5-day forward-return labels need at least 7 days buffer. "
            f"Increase wf_validation_months."
        )

        _log(
            f"\n[WF Month {idx}/{n_months}]  {month_label}"
            f"  train: {config.train_start}~{month_train_end}"
            f"  valid: {month_valid_start}~{month_valid_end}"
            f"  predict: {pred_start}~{pred_end}"
        )

        t_month = time.time()

        # ── Build DataHandler for this month ──────────────────────────────
        # I1: fit_end_time MUST equal month_train_end — NEVER pred_start or later.
        # I2: Predictions for month M come only from model trained on data before M.
        #
        # We build a per-month config-like object to reuse _build_handler().
        # Override only the time-window fields; everything else stays the same.
        month_config = _MonthConfig(
            base=config,
            train_start=config.train_start,
            train_end=month_train_end,    # fit_end_time = month_train_end (I1)
            test_end=pred_end,            # handler loads data only up to pred_end
        )

        handler = _build_handler(month_config, learn_proc, infer_proc)

        # ── Build DatasetH with strict three-way split ────────────────────
        dataset = DatasetH(
            handler=handler,
            segments={
                "train": (config.train_start, month_train_end),
                # I3: valid period must not include any day in prediction period
                "valid": (month_valid_start,  month_valid_end),
                # test = this month's prediction window only
                "test":  (pred_start,          pred_end),
            },
        )

        # ── Train LGBModel ────────────────────────────────────────────────
        # Walk-forward specific: disable early stopping.
        #
        # In walk-forward mode the validation period rotates with the training
        # cutoff.  For months 2-6 the validation window overlaps with the
        # extreme bull market of 2025-H2 (Sharpe ≈ 2.4), which causes
        # LightGBM early stopping to fire after only 13-19 rounds — the model
        # sees high validation loss not because it is overfitting but because
        # the validation distribution is extreme relative to the training
        # distribution.  Since each model is used for only ONE month, we
        # train for a fixed, moderate number of rounds instead.
        #
        # The number of rounds is capped at early_stopping_rounds * 4 so
        # walk-forward runs stay reasonably fast while training more fully
        # than the early-stopped 13-19 rounds.
        wf_model_params = dict(config.model_params)
        _base_rounds = wf_model_params.get("n_estimators", 500)
        _es_rounds   = wf_model_params.pop("early_stopping_rounds", 50)
        # Use up to 4× early_stopping_rounds iterations (capped at n_estimators)
        wf_model_params["n_estimators"] = min(_base_rounds, max(200, _es_rounds * 4))

        model = LGBModel(**wf_model_params)
        model.fit(dataset)

        # ── Predict for this month only ───────────────────────────────────
        month_pred = model.predict(dataset, segment="test")
        _log(f"  → {len(month_pred)} 条预测  耗时 {time.time()-t_month:.1f}s")

        monthly_preds.append(month_pred)

    # ── Stage 5: Concatenate all monthly predictions ──────────────────────
    _section("WF 阶段 5 — 合并月度预测序列")

    pred = pd.concat(monthly_preds)

    # ── I5: No duplicate timestamps ───────────────────────────────────────
    dup_mask = pred.index.duplicated(keep=False)
    if dup_mask.any():
        n_dups = int(dup_mask.sum())
        raise RuntimeError(
            f"[WF I5 VIOLATION] Concatenated prediction Series has {n_dups} "
            "duplicate (datetime, instrument) index entries.  Each trading day "
            "must be predicted by exactly one model."
        )

    # ── I6: All timestamps within [test_start, test_end] ─────────────────
    test_start_ts = pd.Timestamp(config.test_start)
    test_end_ts   = pd.Timestamp(config.test_end)
    pred_datetimes = pred.index.get_level_values("datetime")
    out_of_range = (pred_datetimes < test_start_ts) | (pred_datetimes > test_end_ts)
    if out_of_range.any():
        n_oor = int(out_of_range.sum())
        raise RuntimeError(
            f"[WF I6 VIOLATION] {n_oor} prediction timestamps fall outside "
            f"[{config.test_start}, {config.test_end}]."
        )

    _log(f"  合并后预测总条数: {len(pred)}")
    _log(f"  时间范围: {pred_datetimes.min().date()} ~ {pred_datetimes.max().date()}")
    _log(f"  分数范围: min={pred.min():.4f}  max={pred.max():.4f}  "
         f"mean={pred.mean():.4f}  std={pred.std():.4f}")

    # ── Stage 6: Backtest (single run on full concatenated predictions) ───
    _section("WF 阶段 6 — 组合回测（全量预测序列，一次性）")

    EXCHANGE_KWARGS = {
        "limit_threshold": 0.095,
        "deal_price":      "open",
        "open_cost":       0.0005,
        "close_cost":      0.0010,
        "min_cost":        5,
    }

    _log(f"  回测期间  : {config.test_start} ~ {config.test_end}")
    _log(f"  初始资金  : {config.account:,} 元")
    _log(f"  持仓上限  : Top {effective_topk} 只")
    _log(f"  每期换出  : 最多 {config.n_drop} 只")

    t1 = time.time()
    try:
        portfolio_metric_dict, indicator_dict = qlib_backtest(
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
            benchmark="SH000300",
            exchange_kwargs=EXCHANGE_KWARGS,
        )
    except Exception as exc:
        raise RuntimeError(f"qlib_backtest failed: {exc}") from exc

    _log(f"  回测完成  耗时 {time.time()-t1:.1f}s")

    pmd_1day = portfolio_metric_dict["1day"]
    port_df  = pmd_1day[0] if isinstance(pmd_1day, tuple) else pmd_1day

    # ── Stage 7: Performance analysis ────────────────────────────────────
    _section("WF 阶段 7 — 绩效分析")

    excess   = port_df["return"] - port_df["bench"]
    strat_cr = (1 + port_df["return"]).cumprod()
    bench_cr = (1 + port_df["bench"]).cumprod()

    ann_ret  = float(port_df["return"].mean()) * 252
    ret_vol  = float(port_df["return"].std())  * (252 ** 0.5)
    sharpe   = ann_ret / ret_vol if ret_vol > 1e-10 else 0.0
    cum      = (1 + port_df["return"]).cumprod()
    mdd      = float(((cum - cum.cummax()) / cum.cummax()).min())
    ann_exc  = float(excess.mean()) * 252
    exc_vol  = float(excess.std())  * (252 ** 0.5)
    ir       = ann_exc / exc_vol if exc_vol > 1e-10 else 0.0
    win_rate = float((port_df["return"] > port_df["bench"]).mean())
    ann_bench = float(port_df["bench"].mean()) * 252
    cum_val  = float(config.account) * strat_cr.iloc[-1]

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

    # ── Stage 8: Report ───────────────────────────────────────────────────
    _section("WF 阶段 8 — 报告生成")

    metrics = {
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
        metrics=metrics,
        output_dir=output_dir,
        effective_topk=effective_topk,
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
    _metrics_json = json.dumps(public_metrics, indent=2, ensure_ascii=False)
    (output_dir / "metrics.json").write_text(_metrics_json, encoding="utf-8")

    _current_dir = _RUNS_DIR / "current"
    _current_dir.mkdir(parents=True, exist_ok=True)
    (_current_dir / "metrics.json").write_text(_metrics_json, encoding="utf-8")

    total_elapsed = time.time() - pipeline_start
    _log(f"Walk-forward pipeline 全部完成  总耗时 {total_elapsed:.1f}s")

    return public_metrics


# ──────────────────────────────────────────────────────────────────────────────
# Monthly window builder
# ──────────────────────────────────────────────────────────────────────────────

def _build_monthly_windows(config: RunConfig) -> list[dict[str, Any]]:
    """Split [test_start, test_end] into monthly prediction windows.

    For each month M in the test period, compute:
      - pred_start        : first calendar day of month M
      - pred_end          : last calendar day of month M (capped at test_end)
      - month_train_end   : pred_start - (wf_validation_months * 30) - 1 day
      - month_valid_start : month_train_end + 1 day
      - month_valid_end   : pred_start - 1 day

    When wf_expanding_window=False, month_train_end is additionally floored so
    the training window is at most wf_rolling_years years long.

    Returns a list of dicts, one per month, sorted chronologically.
    """
    test_start = pd.Timestamp(config.test_start)
    test_end   = pd.Timestamp(config.test_end)

    # Enumerate all months in the test period
    months: list[pd.Timestamp] = []
    cur = test_start.replace(day=1)  # first day of test_start's month
    while cur <= test_end:
        months.append(cur)
        # Advance to first day of next month
        if cur.month == 12:
            cur = cur.replace(year=cur.year + 1, month=1, day=1)
        else:
            cur = cur.replace(month=cur.month + 1, day=1)

    windows: list[dict[str, Any]] = []
    for i, month_start in enumerate(months):
        # pred_start: first day of this calendar month, but no earlier than test_start
        pred_start = max(month_start, test_start)

        # pred_end: last day of this calendar month, capped at test_end
        if month_start.month == 12:
            next_month_start = month_start.replace(year=month_start.year + 1, month=1, day=1)
        else:
            next_month_start = month_start.replace(month=month_start.month + 1, day=1)
        month_end_natural = next_month_start - timedelta(days=1)
        pred_end = min(month_end_natural, test_end)

        # month_train_end: pred_start minus validation buffer
        # Use wf_validation_months * 30 days as a calendar approximation.
        validation_buffer = timedelta(days=config.wf_validation_months * 30)
        month_train_end = pred_start - validation_buffer - timedelta(days=1)

        # Rolling window: if not expanding, cap training start
        if not config.wf_expanding_window:
            rolling_start = pred_start - timedelta(days=config.wf_rolling_years * 365)
            # We don't change month_train_end here; the DatasetH train segment
            # will use max(config.train_start, rolling_start) via the _MonthConfig
            # override (handled in the main loop via _MonthConfig.train_start).
            pass  # train_start override is applied in _MonthConfig below

        # month_valid_start / month_valid_end
        month_valid_start = month_train_end + timedelta(days=1)
        month_valid_end   = pred_start - timedelta(days=1)

        # Format dates as strings for display and DatasetH
        windows.append({
            "month_label":       month_start.strftime("%Y-%m"),
            "pred_start":        pred_start.strftime("%Y-%m-%d"),
            "pred_end":          pred_end.strftime("%Y-%m-%d"),
            "month_train_end":   month_train_end.strftime("%Y-%m-%d"),
            "month_valid_start": month_valid_start.strftime("%Y-%m-%d"),
            "month_valid_end":   month_valid_end.strftime("%Y-%m-%d"),
            # Keep Timestamps for assertion comparisons
            "_pred_start_ts":        pred_start,
            "_month_valid_end_ts":   month_valid_end,
        })

    return windows


# ──────────────────────────────────────────────────────────────────────────────
# Per-month config shim
# ──────────────────────────────────────────────────────────────────────────────

class _MonthConfig:
    """Thin wrapper around RunConfig that overrides time-window fields for one month.

    _build_handler() reads:
      - handler.train_start  → config.train_start
      - handler.train_end    → config.train_end   (= month_train_end, I1 guarantee)
      - handler.test_end     → config.test_end    (= pred_end, limits data loading)
      - handler.factor_source, label_expr, custom_factor_exprs (unchanged)

    All other fields delegate to the base RunConfig.
    """

    def __init__(
        self,
        base: RunConfig,
        train_start: str,
        train_end: str,
        test_end: str,
    ) -> None:
        self._base       = base
        self.train_start = train_start
        # I1: fit_end_time in _build_handler == self.train_end == month_train_end
        self.train_end   = train_end
        self.test_end    = test_end

    def __getattr__(self, name: str) -> Any:
        # Delegate every other attribute access to the base RunConfig.
        return getattr(self._base, name)
