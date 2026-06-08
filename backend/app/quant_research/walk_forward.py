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
  4. Train lgb.train() with TrainConvergenceCallback + optional reweighter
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
import lightgbm as lgb

from app.quant_research.pipeline import (
    _log,
    _section,
    _step,
    _resolve_universe,
    _build_handler,
    _clean_model_params,
    _make_reweighter,
    _extract_dataset,
    TrainConvergenceCallback,
    run_backtest,
    EXCHANGE_KWARGS,
    _effective_topk,
)
from app.quant_research.fundamental_data import FundamentalDataLoader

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
    from qlib.data.dataset import DatasetH

    _log(f"  Qlib {qlib.__version__}  LightGBM {lgb.__version__}  加载成功")

    QLIB_DATA_DIR = Path(
        os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")
    ).expanduser()

    # ── Stage 1: Data preparation (once) ────────────────────────────────
    _section("阶段 1 — 市场数据准备（AkShare → Qlib binary）")

    DATA_START = "2015-01-01"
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
        new_listing_days=getattr(config, "new_listing_days", 60),
        min_price=config.min_price,
        min_avg_volume_m=config.min_avg_volume_m,
        # Use data strictly before test_start to avoid look-ahead bias:
        # volume/price/listing checks must not see future (test-period) data.
        volume_ref_end=config.test_start,
        volume_lookback_days=252,   # ≈ 1 trading year
        min_market_cap_b=getattr(config, "min_market_cap_b", 0.0),
        exclude_negative_net_assets=getattr(config, "exclude_negative_net_assets", False),
    )
    total_excl = sum(len(v) for v in excl.values())
    if total_excl:
        _log(f"  P0 过滤: 剩余 {len(bars_dict)} 只（排除 {total_excl} 只）")
        for reason, codes in excl.items():
            if codes:
                _log(f"    {reason}: {len(codes)} 只")

    if not bars_dict:
        raise RuntimeError("No valid stock data loaded — cannot proceed.")

    benchmark_sym = getattr(config, "benchmark", "SH000300")
    _step(f"1.2  获取基准指数（{benchmark_sym}）")
    bench_df = fetch_benchmark(DATA_START, DATA_END, symbol=benchmark_sym)
    _log(f"  {benchmark_sym}: {len(bench_df)} 条  {bench_df['date'].min()} ~ {bench_df['date'].max()}")

    _step("1.3  写入 Qlib binary")
    t1 = time.time()
    global_calendar, _ = write_qlib_data(bars_dict, bench_df, QLIB_DATA_DIR,
                                          benchmark_symbol=benchmark_sym)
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

    # ── Stage 3b: Pre-load fundamental features (if enabled) ────────────
    fund_df_full: pd.DataFrame | None = None
    if config.use_fundamental and config.fundamental_features:
        _section("阶段 3b — 基本面特征预加载")
        _log(f"  特征列表: {config.fundamental_features}")
        try:
            fund_loader = FundamentalDataLoader()
            fund_df_full = fund_loader.load(
                codes=universe_raw,
                start=config.train_start,
                end=config.test_end,
                features=config.fundamental_features,
                trading_dates=pd.DatetimeIndex(
                    pd.to_datetime(global_calendar)
                ),
            )
            _log(f"  基本面特征加载完成: shape={fund_df_full.shape}  "
                 f"features={fund_df_full.columns.tolist()}")
        except Exception as exc:
            _log(f"  ⚠ 基本面特征加载失败 ({exc})，将跳过基本面特征")
            fund_df_full = None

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

    # Convergence-based training: stop when train-MSE improvement over the last
    # conv_window rounds drops below conv_min_delta; max_estimators is a hard cap.
    # This replaces the old fixed n_estimators approach and requires no validation
    # set (avoids distribution-shift misfires from the monthly rolling window).
    lgb_params = _clean_model_params(dict(config.model_params))
    # Normalise key names: LGBModel used "loss", lgb.train uses "objective"
    if "loss" in lgb_params and "objective" not in lgb_params:
        lgb_params["objective"] = lgb_params.pop("loss")
    elif "loss" in lgb_params:
        lgb_params.pop("loss")
    # Strip LGBModel-only keys that lgb.train doesn't accept
    for _key in ("early_stopping_rounds", "n_estimators"):
        lgb_params.pop(_key, None)
    lgb_params.setdefault("verbose", -1)

    effective_topk = _effective_topk(config)
    monthly_preds: list[pd.Series] = []

    # ── Checkpoint: load any previously saved monthly predictions ────────
    _ckpt_dir = output_dir / "checkpoints"
    _ckpt_dir.mkdir(parents=True, exist_ok=True)
    _resumed = 0
    for _ckpt_file in sorted(_ckpt_dir.glob("pred_*.parquet")):
        try:
            _s = pd.read_parquet(_ckpt_file)["score"]
            monthly_preds.append(_s)
            _resumed += 1
        except Exception:
            pass
    if _resumed:
        _log(f"  ✓ 从断点恢复: 已加载 {_resumed} 个月的预测数据")

    # backtest_only 模式：跳过所有训练，直接从断点加载
    if config.backtest_only:
        _log(f"  仅回测模式(backtest_only=True)：跳过训练，从断点加载 {_resumed} 个月的预测数据")
        if _resumed == 0:
            raise RuntimeError("backtest_only=True 但没有找到任何断点文件，请先运行训练")
        # 跳过整个训练循环，直接进入 Stage 5

    if not config.backtest_only:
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

            # ── Checkpoint: skip if prediction already saved ──────────────────
            _ckpt_file = _ckpt_dir / f"pred_{idx:03d}_{month_label}.parquet"
            if _ckpt_file.exists() and idx <= _resumed:
                _log(f"[Month {idx}/{n_months}]  {month_label}  ✓ 已从断点加载，跳过训练")
                continue

            # year_only 模式：跳过非目标年份的训练
            if config.year_only > 0:
                _month_year = int(month_label[:4])
                if _month_year != config.year_only:
                    if not _ckpt_file.exists():
                        _log(f"[Month {idx}/{n_months}]  {month_label}  ⏭ 非目标年份(year_only={config.year_only})，跳过")
                    continue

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
            # We use train-MSE convergence detection (TrainConvergenceCallback) instead
            # of validation-based early stopping. Adding a "valid" segment here would
            # cause the dataset API to expose it, but we deliberately train against only
            # the train set to avoid distribution-shift misfires from the monthly rolling
            # validation window.
            dataset = DatasetH(
                handler=handler,
                segments={
                    "train": (effective_train_start, month_train_end),
                    "test":  (pred_start,             pred_end),
                },
            )
            _log(f"  DatasetH 区间  train=[{effective_train_start}, {month_train_end}]"
                 f"  test=[{pred_start}, {pred_end}]")

            # ── Extract raw arrays from Qlib DatasetH ────────────────────────
            X_tr, y_tr, X_te, train_idx, test_idx = _extract_dataset(dataset)
            _log(f"  train={len(X_tr):,}  test={len(X_te):,}  feat={X_tr.shape[1]}")

            # ── Append fundamental features (optional) ────────────────────────
            if fund_df_full is not None and not fund_df_full.empty:
                X_tr, X_te = _merge_fundamental(X_tr, X_te, train_idx, test_idx, fund_df_full)
                _log(f"  基本面特征合并后: feat={X_tr.shape[1]}")

            # Sample reweighting (disabled by default; reweight_halflife_months=0)
            reweighter = _make_reweighter(config, month_train_end)
            w_tr = None
            if reweighter is not None:
                from qlib.data.dataset.handler import DataHandlerLP
                df_tr_full = dataset.prepare(
                    "train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L
                )
                w_full = reweighter.reweight(df_tr_full)
                # Apply the same NaN/inf mask used in _extract_dataset
                X_raw = df_tr_full["feature"].values.astype(np.float32)
                y_raw = df_tr_full["label"].squeeze().values.astype(np.float32)
                mask  = ~np.isnan(y_raw) & np.isfinite(X_raw).all(axis=1)
                w_tr  = w_full[mask]

            # ── Train with convergence callback ──────────────────────────────
            dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, free_raw_data=False)
            cb = TrainConvergenceCallback(
                window=config.conv_window,
                min_delta=config.conv_min_delta,
                log_period=50,
            )
            evals_result: dict = {}
            _log(f"  收敛判定: Δ{config.conv_window} < {config.conv_min_delta}  上限={config.max_estimators}")

            try:
                booster = lgb.train(
                    params=lgb_params,
                    train_set=dtrain,
                    num_boost_round=config.max_estimators,
                    valid_sets=[dtrain],
                    valid_names=["train"],
                    callbacks=[lgb.record_evaluation(evals_result), cb],
                )
            except lgb.callback.EarlyStopException:
                pass  # lgb>=4.x handles this internally; cb.converged_at has the answer

            # Check convergence via callback state (works for both lgb 3.x and 4.x)
            if cb.converged_at is not None:
                actual_iters = cb.converged_at
                _log(f"  ✅ 收敛于 iter={actual_iters}  "
                     f"train_mse={cb.train_losses[actual_iters - 1]:.6f}")
            else:
                actual_iters = len(cb.train_losses)
                _log(f"  ⚠ 达到上限 {actual_iters} 轮仍未收敛")

            pred_vals = booster.predict(X_te)
            month_pred = pd.Series(pred_vals, index=test_idx, name="score")

            _log(f"  → {len(month_pred)} 条预测  ({actual_iters} 轮)  耗时 {time.time()-t_month:.1f}s")
            monthly_preds.append(month_pred)

            # ── Checkpoint: save prediction to disk ──────────────────────────
            try:
                month_pred.to_frame("score").to_parquet(_ckpt_file)
            except Exception as _e:
                _log(f"  ⚠ 断点保存失败: {_e}")

            # ── Per-month mini backtest (same metrics as final) ───────────────
            _m = _run_monthly_backtest(month_pred, config, pred_start, pred_end, effective_topk)
            if _m:
                _log(f"\n  ┌─ 月度指标 {month_label} ({_m['n_days']}个交易日)")
                _log(f"  │  累计收益    策略={_m['cum_ret']:+.2%}  基准={_m['cum_bench']:+.2%}  超额={_m['cum_ret']-_m['cum_bench']:+.2%}")
                _log(f"  │  年化收益率  策略={_m['ann_ret']:+.2%}  基准={_m['ann_bench']:+.2%}")
                _log(f"  │  年化波动率  {_m['ret_vol']:.2%}  最大回撤={_m['mdd']:.2%}")
                _log(f"  └─ 夏普={_m['sharpe']:.3f}  IR={_m['ir']:.3f}  日胜率={_m['win_rate']:.1%}  月末资产={_m['cum_val']:,.0f}")

    # year_only 模式：训练完目标年份后退出，不运行回测
    if config.year_only > 0:
        trained = sum(1 for p in _ckpt_dir.glob("pred_*.parquet") if True)
        _log(f"\n  年度训练完成 (year_only={config.year_only})，已保存断点 {trained} 个，退出（不运行回测）")
        config.to_json(str(output_dir / "config.json"))
        return {"year_only": config.year_only, "checkpoints_saved": trained}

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


# ── Fundamental feature merger ───────────────────────────────────────────────

def _merge_fundamental(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    train_idx: "pd.MultiIndex",
    test_idx: "pd.MultiIndex",
    fund_df: "pd.DataFrame",
) -> tuple[np.ndarray, np.ndarray]:
    """Append fundamental feature columns to X_tr and X_te.

    Parameters
    ----------
    X_tr, X_te:
        Feature arrays from Qlib (float32).
    train_idx, test_idx:
        MultiIndex (datetime, instrument) aligned with X_tr / X_te rows.
    fund_df:
        MultiIndex DataFrame (datetime, instrument) × fund_* columns,
        as returned by FundamentalDataLoader.load().

    Returns
    -------
    (X_tr_aug, X_te_aug) with fundamental columns appended.
    Missing rows are filled with 0.5 (cross-section median after rank-norm).
    """
    fill_val = 0.5

    def _extract_rows(idx: "pd.MultiIndex") -> np.ndarray:
        """Vectorised extraction of fund_df rows for a given MultiIndex.

        1. Strip tz from datetime level (Qlib uses tz-aware UTC; fund_df is tz-naive).
        2. Attempt a bulk reindex — O(N log N).
        3. For rows still missing (calendar mismatch or new listings), fall back to
           a per-instrument nearest-date lookup, capped at fund_df dates.
        """
        # Strip timezone so MultiIndex levels are comparable
        dt_raw = idx.get_level_values("datetime")
        if hasattr(dt_raw, "tz") and dt_raw.tz is not None:
            dt_raw = dt_raw.tz_localize(None)
        inst_raw = idx.get_level_values("instrument")
        clean_idx = pd.MultiIndex.from_arrays(
            [dt_raw, inst_raw], names=["datetime", "instrument"]
        )

        # Bulk reindex — fills exact matches, NaN for misses
        aligned = fund_df.reindex(clean_idx)
        result = aligned.values.astype(np.float32)
        nan_rows = np.where(~np.isfinite(result).all(axis=1))[0]

        if len(nan_rows) > 0:
            # Build per-instrument sorted slices once, reuse for all missing rows
            inst_cache: dict[str, pd.DataFrame] = {}
            for i in nan_rows:
                dt, inst = dt_raw[i], inst_raw[i]
                if inst not in inst_cache:
                    try:
                        inst_cache[inst] = fund_df.xs(inst, level="instrument").sort_index()
                    except KeyError:
                        inst_cache[inst] = pd.DataFrame()
                inst_slice = inst_cache[inst]
                if inst_slice.empty:
                    result[i] = fill_val
                    continue
                avail = inst_slice.index[inst_slice.index <= dt]
                if len(avail) > 0:
                    vals = inst_slice.loc[avail[-1]].values.astype(np.float32)
                    mask_nan = ~np.isfinite(vals)
                    vals[mask_nan] = fill_val
                    result[i] = vals
                else:
                    result[i] = fill_val

        # Final safety: replace any remaining NaN/inf with fill_val
        bad = ~np.isfinite(result)
        result[bad] = fill_val
        return result

    fund_tr = _extract_rows(train_idx)
    fund_te = _extract_rows(test_idx)

    X_tr_aug = np.concatenate([X_tr, fund_tr], axis=1)
    X_te_aug = np.concatenate([X_te, fund_te], axis=1)
    return X_tr_aug, X_te_aug


# ── Per-month mini backtest ───────────────────────────────────────────────────

def _run_monthly_backtest(
    pred: "pd.Series",
    config: "RunConfig",
    start_time: str,
    end_time: str,
    effective_topk: int,
) -> dict | None:
    """Run a lightweight single-month backtest and return the same metrics as
    the full run_backtest().  Called inline inside the walk-forward loop so the
    operator can see realised performance as each month completes.
    """
    from qlib.backtest import backtest as qlib_backtest

    try:
        portfolio_metric_dict, _ = qlib_backtest(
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
            start_time=start_time,
            end_time=end_time,
            account=config.account,
            benchmark=getattr(config, "benchmark", "SH000300"),
            exchange_kwargs=EXCHANGE_KWARGS,
        )
    except Exception as exc:
        _log(f"  ⚠ 月度回测失败: {exc}")
        return None

    pmd_1day = portfolio_metric_dict["1day"]
    port_df  = pmd_1day[0] if isinstance(pmd_1day, tuple) else pmd_1day

    if port_df is None or port_df.empty:
        return None

    excess   = port_df["return"] - port_df["bench"]
    strat_cr = (1 + port_df["return"]).cumprod()
    bench_cr = (1 + port_df["bench"]).cumprod()

    ann_ret   = float(port_df["return"].mean()) * 252
    ret_vol   = float(port_df["return"].std())  * (252 ** 0.5)
    sharpe    = ann_ret / ret_vol if ret_vol > 1e-10 else 0.0
    mdd       = float(((strat_cr - strat_cr.cummax()) / strat_cr.cummax()).min())
    ann_exc   = float(excess.mean()) * 252
    exc_vol   = float(excess.std())  * (252 ** 0.5)
    ir        = ann_exc / exc_vol if exc_vol > 1e-10 else 0.0
    win_rate  = float((port_df["return"] > port_df["bench"]).mean())
    ann_bench = float(port_df["bench"].mean()) * 252
    cum_ret   = float(strat_cr.iloc[-1] - 1)
    cum_bench = float(bench_cr.iloc[-1] - 1)
    cum_val   = float(config.account) * strat_cr.iloc[-1]

    return {
        "ann_ret":   ann_ret,
        "ann_bench": ann_bench,
        "ann_exc":   ann_exc,
        "ret_vol":   ret_vol,
        "mdd":       mdd,
        "sharpe":    sharpe,
        "ir":        ir,
        "win_rate":  win_rate,
        "cum_ret":   cum_ret,
        "cum_bench": cum_bench,
        "cum_val":   cum_val,
        "n_days":    len(port_df),
    }


# ── Backward-compat alias ─────────────────────────────────────────────────────
run_walk_forward = run
