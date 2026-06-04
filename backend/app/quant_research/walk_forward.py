"""Walk-forward monthly retraining pipeline — the single entry point for training + backtest.

Algorithm
---------
For test period [test_start, test_end], split into monthly chunks.
For each month M:
  1. Strict date boundaries (no future leakage):
       pred_start        = first day of M
       pred_end          = last day of M (capped at test_end)
       month_train_end   = pred_start − wf_validation_months*30d − 1d
       month_valid_start = month_train_end + 1d
       month_valid_end   = pred_start − 1d
  2. Build DataHandler with end_time=pred_end, fit_end_time=month_train_end (I1)
  3. Build DatasetH: train=[train_start, month_train_end], valid=[...], test=[pred_start, pred_end]
  4. Train LGBModel with reweighter (if configured)
  5. Predict for this month only

After all months: concatenate → single qlib_backtest → metrics + report.

Data-isolation invariants:
  I1. fit_end_time == month_train_end (never pred_start or later)
  I2. Model for month M trained only on data before M
  I3. Validation period does not overlap prediction period
  I4. month_valid_end < pred_start (asserted before every fit)
  I5. Concatenated predictions have no duplicate timestamps
  I6. All prediction timestamps within [test_start, test_end]
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import date as _date, datetime, timedelta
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
from app.quant_research.pipeline import (
    _log,
    _section,
    _step,
    _resolve_universe,
    _build_handler,
    _clean_model_params,
    _make_reweighter,
    run_backtest,
)

_REPO_DIR = Path(__file__).parent.parent.parent.parent
_RUNS_DIR  = _REPO_DIR / "runs"


# ── Public entry point ────────────────────────────────────────────────────────

def run(config: RunConfig) -> dict[str, Any]:
    """Walk-forward pipeline: monthly retrain + single backtest.

    Returns public metrics dict:
        annualized_return, sharpe_ratio, max_drawdown,
        information_ratio, win_rate, report_path
    """
    pipeline_start = time.time()

    run_id = config.run_id or datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    config.run_id = run_id

    output_dir = _RUNS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    config.to_json(str(output_dir / "config.json"))

    # ── Stage 0: Import Qlib ─────────────────────────────────────────────
    _section("阶段 0 — 环境与依赖检查")
    _log("正在加载 Qlib 核心模块...")

    import qlib
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH

    _log(f"  Qlib {qlib.__version__} 所有核心模块加载成功")

    QLIB_DATA_DIR = Path(
        os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")
    ).expanduser()

    # ── Stage 1: Data preparation (once) ────────────────────────────────
    _section("阶段 1 — 市场数据准备（AkShare → Qlib binary）")

    DATA_START = "2016-01-01"
    DATA_END   = config.test_end

    _step("1.0  解析股票池")
    universe_raw  = _resolve_universe(config)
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
        for reason, codes in excl.items():
            if codes:
                _log(f"    {reason}: {len(codes)} 只")

    if not bars_dict:
        raise RuntimeError("No valid stock data loaded — cannot proceed.")

    _step("1.2  获取沪深300指数（benchmark）")
    bench_df = fetch_benchmark(DATA_START, DATA_END)
    _log(f"  沪深300: {len(bench_df)} 条  {bench_df['date'].min()} ~ {bench_df['date'].max()}")

    _step("1.3  写入 Qlib binary")
    t1 = time.time()
    global_calendar, _ = write_qlib_data(bars_dict, bench_df, QLIB_DATA_DIR)
    _log(f"  全局日历: {len(global_calendar)} 个交易日  "
         f"{global_calendar[0]} ~ {global_calendar[-1]}")
    _log(f"  写入 {len(bars_dict)} 只股票 + CSI300  耗时 {time.time()-t1:.1f}s")

    # ── Stage 2: Qlib init (once) ────────────────────────────────────────
    _section("阶段 2 — Qlib 初始化")

    from qlib.constant import REG_CN
    t1 = time.time()
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    _log(f"  Qlib 初始化成功  耗时 {time.time()-t1:.1f}s")

    # ── Stage 3: Monthly windows ─────────────────────────────────────────
    _section("阶段 3 — 构建月度预测窗口")

    monthly_windows = _build_monthly_windows(config)
    n_months = len(monthly_windows)
    _log(f"  预测期: {config.test_start} ~ {config.test_end}  共 {n_months} 个月")

    # ── Stage 4: Per-month train + predict ──────────────────────────────
    _section("阶段 4 — 逐月训练与预测")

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
        # label CSRankNorm omitted from infer_proc: labels are unknown at inference
    ]

    # Walk-forward: always train for fixed n_estimators rounds.
    # early_stopping_rounds is removed because the validation window rotates monthly
    # — its distribution is often out-of-distribution relative to training, so early
    # stopping would fire prematurely on "bad" months.
    wf_model_params = _clean_model_params(dict(config.model_params))
    wf_model_params.pop("early_stopping_rounds", None)

    monthly_preds: list[pd.Series] = []

    for idx, window in enumerate(monthly_windows, start=1):
        month_label           = window["month_label"]
        pred_start            = window["pred_start"]
        pred_end              = window["pred_end"]
        month_train_end       = window["month_train_end"]
        month_valid_start     = window["month_valid_start"]
        month_valid_end       = window["month_valid_end"]
        effective_train_start = window["effective_train_start"]

        # I4: validation must not overlap prediction
        assert month_valid_end < pred_start, (
            f"[I4 VIOLATION] month_valid_end ({month_valid_end}) >= "
            f"pred_start ({pred_start}) for {month_label}"
        )

        # Label look-ahead guard: need ≥7 days between train_end and pred_start
        _gap = (_date.fromisoformat(pred_start) - _date.fromisoformat(month_train_end)).days
        assert _gap >= 7, (
            f"[LABEL LOOK-AHEAD RISK] only {_gap}d gap for {month_label}. "
            "Increase wf_validation_months."
        )

        _log(
            f"\n[Month {idx}/{n_months}]  {month_label}"
            f"  train: {effective_train_start}~{month_train_end}"
            f"  valid: {month_valid_start}~{month_valid_end}"
            f"  predict: {pred_start}~{pred_end}"
        )
        t_month = time.time()

        # Build handler: fit_end_time=month_train_end (I1/I2, no future leakage)
        # train_start respects expanding vs rolling window setting
        month_config = _MonthConfig(
            base=config,
            train_start=effective_train_start,
            train_end=month_train_end,
            test_end=pred_end,
        )
        handler = _build_handler(month_config, learn_proc, infer_proc)
        # DO NOT include "valid" in DatasetH segments.
        #
        # LGBModel._prepare_data() adds valid to lgb.train's valid_sets only when
        # "valid" is present in dataset.segments.  lgb.early_stopping then tracks
        # valid loss and sets model.best_iteration = argmin(valid_loss), which
        # TRUNCATES the model to that many trees regardless of whether early stopping
        # actually fired.
        #
        # When valid distribution differs from train (regime shift, e.g. 2025H2 bull
        # market as valid for a model trained on 2020-2025), valid loss is worst at
        # round 1, so best_iteration=1 and the model ends up with only 1 tree.
        #
        # Fix: omit "valid" so LightGBM trains for exactly n_estimators rounds with
        # no early stopping or best_iteration truncation.
        dataset = DatasetH(
            handler=handler,
            segments={
                "train": (effective_train_start, month_train_end),
                "test":  (pred_start,             pred_end),
            },
        )

        reweighter = _make_reweighter(config, month_train_end)
        model = LGBModel(**wf_model_params)
        model.fit(dataset, reweighter=reweighter)
        month_pred = model.predict(dataset, segment="test")

        _log(f"  → {len(month_pred)} 条预测  耗时 {time.time()-t_month:.1f}s")
        monthly_preds.append(month_pred)

    # ── Stage 5: Merge predictions ───────────────────────────────────────
    _section("阶段 5 — 合并月度预测序列")

    pred = pd.concat(monthly_preds)

    # I5: no duplicate timestamps
    if pred.index.duplicated().any():
        n_dup = int(pred.index.duplicated().sum())
        raise RuntimeError(f"[I5] {n_dup} duplicate timestamps in concatenated predictions.")

    # I6: all timestamps within [test_start, test_end]
    ts_start = pd.Timestamp(config.test_start)
    ts_end   = pd.Timestamp(config.test_end)
    dates    = pred.index.get_level_values("datetime")
    oor      = (dates < ts_start) | (dates > ts_end)
    if oor.any():
        raise RuntimeError(f"[I6] {int(oor.sum())} predictions outside test window.")

    _log(f"  合并后预测总条数: {len(pred)}")
    _log(f"  时间范围: {dates.min().date()} ~ {dates.max().date()}")
    _log(f"  分数范围: min={pred.min():.4f}  max={pred.max():.4f}  "
         f"mean={pred.mean():.4f}  std={pred.std():.4f}")

    # ── Stage 6-8: Backtest + report ─────────────────────────────────────
    public_metrics = run_backtest(config, pred, output_dir)

    total_elapsed = time.time() - pipeline_start
    _log(f"Pipeline 全部完成  总耗时 {total_elapsed:.1f}s")

    return public_metrics


# ── Monthly window builder ────────────────────────────────────────────────────

def _build_monthly_windows(config: RunConfig) -> list[dict[str, Any]]:
    """Split [test_start, test_end] into monthly prediction windows."""
    test_start = pd.Timestamp(config.test_start)
    test_end   = pd.Timestamp(config.test_end)

    months: list[pd.Timestamp] = []
    cur = test_start.replace(day=1)
    while cur <= test_end:
        months.append(cur)
        cur = (cur + pd.DateOffset(months=1)).replace(day=1)

    windows: list[dict[str, Any]] = []
    for month_start in months:
        pred_start = max(month_start, test_start)
        next_month = (month_start + pd.DateOffset(months=1)).replace(day=1)
        pred_end   = min(next_month - timedelta(days=1), test_end)

        # valid = 紧接 train 之后的1个月，作为 early stopping 监控窗口
        # train_end = pred_start 前推 wf_validation_months 个月 - 1天
        # valid = [train_end+1, pred_start-1]  ≈ wf_validation_months 个月
        validation_buffer = timedelta(days=config.wf_validation_months * 30)
        month_train_end   = pred_start - validation_buffer - timedelta(days=1)
        month_valid_start = month_train_end + timedelta(days=1)
        month_valid_end   = pred_start - timedelta(days=1)

        # Rolling vs expanding training window
        # Rolling: 从 month_train_end（训练截止日）往前推 wf_rolling_years 年
        # 用 month_train_end 而非 pred_start，确保 train 窗口精确为 rolling_years 年
        if config.wf_expanding_window:
            effective_train_start = config.train_start
        else:
            rolling_start = pd.Timestamp(month_train_end) - pd.DateOffset(years=config.wf_rolling_years)
            effective_train_start = max(
                rolling_start.strftime("%Y-%m-%d"), config.train_start
            )

        windows.append({
            "month_label":          month_start.strftime("%Y-%m"),
            "pred_start":           pred_start.strftime("%Y-%m-%d"),
            "pred_end":             pred_end.strftime("%Y-%m-%d"),
            "month_train_end":      month_train_end.strftime("%Y-%m-%d"),
            "month_valid_start":    month_valid_start.strftime("%Y-%m-%d"),
            "month_valid_end":      month_valid_end.strftime("%Y-%m-%d"),
            "effective_train_start": effective_train_start,
            "_pred_start_ts":       pred_start,
            "_month_valid_end_ts":  month_valid_end,
        })

    return windows


# ── Per-month config shim ─────────────────────────────────────────────────────

class _MonthConfig:
    """Wraps RunConfig, overriding train_end and test_end for one monthly window."""

    def __init__(
        self,
        base: RunConfig,
        train_start: str,
        train_end: str,
        test_end: str,
    ) -> None:
        self._base       = base
        self.train_start = train_start
        self.train_end   = train_end   # I1: fit_end_time == month_train_end
        self.test_end    = test_end

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


# ── Backward-compat alias ─────────────────────────────────────────────────────
run_walk_forward = run
