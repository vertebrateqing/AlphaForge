#!/usr/bin/env python3
"""
Walk-forward run：训练直到 train loss 收敛（不依赖验证集）。

收敛判定：连续 CONV_WINDOW 轮内 train MSE 改善 < CONV_MIN_DELTA 时停止。
上限 MAX_ESTIMATORS = 2000，防止无限循环。

Usage:
    python scripts/run_convergence.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.quant_research.config import RunConfig
from app.quant_research.data import (
    fetch_bars, fetch_benchmark, write_qlib_data, filter_tradeable_universe,
)
from app.quant_research.pipeline import (
    _log, _section, _step, _resolve_universe, _build_handler, run_backtest,
    _extract_dataset,
)
from app.quant_research.walk_forward import _build_monthly_windows, _MonthConfig

_REPO_DIR  = Path(__file__).parent.parent
_RUNS_DIR  = _REPO_DIR / "runs"
OUTPUT_DIR = _RUNS_DIR / "convergence"

# ── Hyperparams ───────────────────────────────────────────────────────────────
MAX_ESTIMATORS  = 1200   # 上限（lr=0.05+中等正则预计600-900轮收敛）
CONV_WINDOW     = 50     # 检测窗口（轮数）——更快检测平台期
CONV_MIN_DELTA  = 0.001  # 校准到 lr=0.05 的步长量级
LOG_PERIOD      = 25     # 每 N 轮打印一次日志

# 调参说明（本次 v3）：
#   - lr 0.03→0.05：步幅更大，800轮内可达正则化 floor
#   - lambda_l1 60→120, lambda_l2 180→320：适度恢复正则，
#     让 loss floor 更高、平台期更容易被检测到
#   - num_leaves 100→80：配合更高正则，防止树结构过深
#   - min_child_samples 80→60：放开叶节点粒度
#   - topk/n_drop/label 在 config 中调整（见下方 main()）
LGB_PARAMS = {
    "objective":               "mse",
    "learning_rate":           0.05,
    "max_depth":               7,
    "num_leaves":              80,
    "colsample_bytree":        0.85,
    "subsample":               0.85,
    "lambda_l1":               120.0,
    "lambda_l2":               320.0,
    "num_threads":             4,
    "seed":                    42,
    "min_child_samples":       60,
    "feature_fraction_bynode": 0.8,
    "verbose":                 -1,
}


# ── Train-loss convergence callback ──────────────────────────────────────────

class TrainConvergenceCallback:
    """Stop when train MSE improvement over last CONV_WINDOW iters < CONV_MIN_DELTA."""

    def __init__(self, window: int, min_delta: float, log_period: int,
                 log_lines: list[str]) -> None:
        self.window     = window
        self.min_delta  = min_delta
        self.log_period = log_period
        self.log_lines  = log_lines
        self.train_losses: list[float] = []
        self.converged_at: int | None  = None

    def __call__(self, env) -> None:
        i = env.iteration + 1
        tr = next(v for n, _, v, _ in env.evaluation_result_list if n == "train")
        self.train_losses.append(tr)

        # Convergence check after first full window
        if i >= self.window:
            delta = self.train_losses[-self.window] - tr   # always >= 0
            converged = delta < self.min_delta
        else:
            delta = float("nan")
            converged = False

        line = (f"  {i:5d}  train_mse={tr:.6f}  "
                f"Δ{self.window}={delta:+.6f}"
                + ("  ← CONVERGED" if converged else ""))
        self.log_lines.append(line.strip())

        if i == 1 or i % self.log_period == 0 or converged:
            _log(line)

        if converged:
            self.converged_at = i
            raise lgb.callback.EarlyStopException(i - 1, [("train", "l2", tr, False)])


# _extract_dataset is imported from pipeline.py (shared implementation)


# ── Loss curve plot ───────────────────────────────────────────────────────────

def _plot(monthly_losses: list[list[float]],
          conv_iters: list[int | None],
          month_labels: list[str],
          conv_window: int,
          conv_min_delta: float) -> Path:
    n   = len(monthly_losses)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4), squeeze=False)
    for col, (losses, ci, label) in enumerate(
            zip(monthly_losses, conv_iters, month_labels)):
        ax    = axes[0][col]
        iters = list(range(1, len(losses)+1))
        ax.plot(iters, losses, color="#1f77b4", linewidth=1.2, label="Train MSE")
        if ci:
            ax.axvline(ci, color="red", linestyle="--", alpha=0.7,
                       label=f"收敛 iter={ci}")
        ax.set_title(f"{label}\n(收敛@{ci or 'N/A'}轮)", fontsize=10)
        ax.set_xlabel("Iter"); ax.set_ylabel("Train MSE")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.suptitle(
        f"Train-Loss Convergence  window={conv_window}  Δ<{conv_min_delta}",
        fontsize=12)
    plt.tight_layout()
    out = OUTPUT_DIR / "loss_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    cfg = RunConfig.from_json(str(_RUNS_DIR / "current" / "config.json"))
    run_id = f"convergence_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
    cfg.run_id = run_id

    # Derive runtime params from config (single source of truth is config.json)
    conv_window    = cfg.conv_window
    conv_min_delta = cfg.conv_min_delta
    max_estimators = cfg.max_estimators

    # Build lgb-native param dict from cfg.model_params
    lgb_params = dict(cfg.model_params)
    if "loss" in lgb_params and "objective" not in lgb_params:
        lgb_params["objective"] = lgb_params.pop("loss")
    elif "loss" in lgb_params:
        lgb_params.pop("loss")
    for _k in ("early_stopping_rounds", "n_estimators"):
        lgb_params.pop(_k, None)
    lgb_params.setdefault("verbose", -1)

    cfg.hypothesis = (
        f"train-loss convergence | topk={cfg.topk}, n_drop={cfg.n_drop}, "
        f"label={cfg.label_expr} | "
        f"lr={lgb_params.get('learning_rate')} | "
        f"window={conv_window}, Δ<{conv_min_delta}, max={max_estimators}"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.to_json(str(OUTPUT_DIR / "config.json"))

    # ── Stage 0-2: identical boilerplate ─────────────────────────────────
    _section("阶段 0 — 加载依赖")
    import qlib
    from qlib.data.dataset import DatasetH
    from qlib.constant import REG_CN
    _log(f"  Qlib {qlib.__version__}  |  LightGBM {lgb.__version__}")
    _log(f"  收敛参数: window={conv_window}  Δ<{conv_min_delta}  max={max_estimators}")

    QLIB_DATA_DIR = Path(
        os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")
    ).expanduser()

    _section("阶段 1 — 市场数据准备")
    universe_raw = _resolve_universe(cfg)
    _log(f"  股票池: {len(universe_raw)} 只")
    bars_dict: dict[str, pd.DataFrame] = {}
    t0 = time.time()
    for code in universe_raw:
        df = fetch_bars(code, "2016-01-01", cfg.test_end)
        if not df.empty and len(df) >= 200:
            bars_dict[code] = df
    _log(f"  加载 {len(bars_dict)}/{len(universe_raw)} 只  耗时 {time.time()-t0:.1f}s")
    bars_dict, excl = filter_tradeable_universe(
        bars_dict, filter_st=cfg.filter_st, filter_suspended=cfg.filter_suspended,
        filter_new_listing=cfg.filter_new_listing, min_price=cfg.min_price,
        min_avg_volume_m=cfg.min_avg_volume_m,
    )
    bench_df = fetch_benchmark("2016-01-01", cfg.test_end)
    write_qlib_data(bars_dict, bench_df, QLIB_DATA_DIR)

    _section("阶段 2 — Qlib 初始化")
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    _log("  Qlib 初始化完成")

    _section("阶段 3 — 月度窗口")
    monthly_windows = _build_monthly_windows(cfg)
    n_months = len(monthly_windows)
    _log(f"  {cfg.test_start} ~ {cfg.test_end}  共 {n_months} 个月")
    for w in monthly_windows:
        _log(f"  [{w['month_label']}]  "
             f"train: {w['effective_train_start']}~{w['month_train_end']}  "
             f"pred: {w['pred_start']}~{w['pred_end']}")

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
    ]

    # ── Stage 4: Per-month train until convergence ────────────────────────
    _section("阶段 4 — 逐月训练（train loss 收敛）")

    monthly_preds:  list[pd.Series] = []
    monthly_losses: list[list[float]] = []
    conv_iters:     list[int | None]  = []
    month_labels:   list[str]         = []
    all_log_lines: list[str] = [
        f"# Train-Loss Convergence Run  |  {datetime.utcnow().isoformat()}Z",
        f"# window={conv_window}  min_delta={conv_min_delta}  max={max_estimators}",
        f"# lr={lgb_params.get('learning_rate')}  num_leaves={lgb_params.get('num_leaves')}",
        "",
    ]
    month_summaries: list[dict] = []

    for idx, window in enumerate(monthly_windows, start=1):
        month_label           = window["month_label"]
        pred_start            = window["pred_start"]
        pred_end              = window["pred_end"]
        month_train_end       = window["month_train_end"]
        month_valid_start     = window["month_valid_start"]
        month_valid_end       = window["month_valid_end"]
        effective_train_start = window["effective_train_start"]

        _log(f"\n{'='*65}")
        _log(f"  月份 {idx}/{n_months}: {month_label}")
        _log(f"  Train : {effective_train_start} ~ {month_train_end}")
        _log(f"  Pred  : {pred_start} ~ {pred_end}")
        _log(f"  收敛判定: 连续{conv_window}轮改善 < {conv_min_delta}")
        _log(f"{'='*65}")
        t_month = time.time()

        month_cfg = _MonthConfig(base=cfg, train_start=effective_train_start,
                                 train_end=month_train_end, test_end=pred_end)
        handler = _build_handler(month_cfg, learn_proc, infer_proc)
        dataset = DatasetH(
            handler=handler,
            segments={
                "train": (effective_train_start, month_train_end),
                "test":  (pred_start, pred_end),
            },
        )

        X_tr, y_tr, X_te, test_idx = _extract_dataset(dataset)
        _log(f"  train={len(X_tr):,}  test={len(X_te):,}  feat={X_tr.shape[1]}")

        dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)

        log_lines_month: list[str] = [f"## {month_label}"]
        cb = TrainConvergenceCallback(
            window=conv_window, min_delta=conv_min_delta,
            log_period=LOG_PERIOD, log_lines=log_lines_month,
        )

        _log(f"\n  {'Iter':>5}  {'train_mse':>12}  {'Δ'+str(conv_window):>12}")
        _log("  " + "-" * 42)
        evals_result: dict = {}

        try:
            booster = lgb.train(
                params=lgb_params,
                train_set=dtrain,
                num_boost_round=max_estimators,
                valid_sets=[dtrain],
                valid_names=["train"],
                callbacks=[lgb.record_evaluation(evals_result), cb],
            )
        except lgb.callback.EarlyStopException:
            pass  # lgb>=4.x handles internally; cb.converged_at has the answer

        if cb.converged_at is not None:
            converged_at = cb.converged_at
            actual_iters = converged_at
            _log(f"\n  ✅ 收敛于 iter={converged_at}  "
                 f"train_mse={cb.train_losses[converged_at-1]:.6f}")
        else:
            converged_at = None
            actual_iters = len(cb.train_losses)
            _log(f"\n  ⚠ 达到上限 {max_estimators} 轮仍未收敛")

        all_log_lines += log_lines_month + [""]
        train_losses = evals_result["train"]["l2"]

        pred_vals   = booster.predict(X_te)
        pred_series = pd.Series(pred_vals, index=test_idx, name="score")

        monthly_preds.append(pred_series)
        monthly_losses.append(train_losses)
        conv_iters.append(converged_at)
        month_labels.append(month_label)

        month_summaries.append({
            "month":           month_label,
            "train_n":         int(len(X_tr)),
            "actual_iters":    actual_iters,
            "converged_at":    converged_at,
            "train_mse_start": float(train_losses[0]),
            "train_mse_final": float(train_losses[-1]),
            "train_mse_drop":  float(train_losses[0] - train_losses[-1]),
            "elapsed_s":       round(time.time() - t_month, 1),
        })
        _log(f"  → 预测 {len(pred_series)} 条  耗时 {time.time()-t_month:.1f}s")

    # ── Stage 5-6: Log + Plot ─────────────────────────────────────────────
    _section("阶段 5 — 保存日志")
    log_path = OUTPUT_DIR / "loss_log.txt"
    log_path.write_text("\n".join(all_log_lines), encoding="utf-8")
    _log(f"  → {log_path}")

    _section("阶段 6 — 绘制收敛曲线")
    curve_path = _plot(monthly_losses, conv_iters, month_labels,
                       conv_window, conv_min_delta)
    _log(f"  → {curve_path}")

    # ── Stage 7: Merge + Backtest ─────────────────────────────────────────
    _section("阶段 7 — 合并预测")
    pred = pd.concat(monthly_preds)
    if pred.index.duplicated().any():
        raise RuntimeError("重复时间戳")
    dates = pred.index.get_level_values("datetime")
    _log(f"  {len(pred):,} 条  {dates.min().date()} ~ {dates.max().date()}")

    public_metrics = run_backtest(cfg, pred, OUTPUT_DIR)

    # ── Summary ───────────────────────────────────────────────────────────
    _section("═══  Train-Loss收敛基准结果  ═══")
    _log(f"\n  收敛情况")
    _log(f"  {'月份':<10} {'收敛轮数':>8} {'MSE初':>12} {'MSE末':>12} {'MSE↓':>10} {'耗时':>8}")
    _log("  " + "-" * 60)
    for s in month_summaries:
        ci = str(s["converged_at"]) if s["converged_at"] else f">{max_estimators}"
        _log(f"  {s['month']:<10} {ci:>8}  "
             f"{s['train_mse_start']:>12.6f}  {s['train_mse_final']:>12.6f}  "
             f"{s['train_mse_drop']:>10.6f}  {s['elapsed_s']:>7.1f}s")

    _log(f"\n  回测指标（{cfg.test_start} ~ {cfg.test_end}）")
    _log(f"  {'年化收益率':<22} {public_metrics['annualized_return']:>+10.2%}")
    _log(f"  {'最大回撤':<22} {public_metrics['max_drawdown']:>10.2%}")
    _log(f"  {'夏普比率':<22} {public_metrics['sharpe_ratio']:>10.3f}")
    _log(f"  {'信息比率（IR）':<22} {public_metrics['information_ratio']:>10.3f}")
    _log(f"  {'日胜率':<22} {public_metrics['win_rate']:>10.1%}")

    summary = {
        **public_metrics,
        "run_id": run_id,
        "conv_window": conv_window,
        "conv_min_delta": conv_min_delta,
        "max_estimators": max_estimators,
        "month_summaries": month_summaries,
        "loss_log": str(log_path),
        "loss_curve": str(curve_path),
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _log(f"\n  报告: {public_metrics['report_path']}")
    _log(f"  曲线: {curve_path}")


if __name__ == "__main__":
    main()
