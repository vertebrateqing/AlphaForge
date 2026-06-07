#!/usr/bin/env python3
"""
Walk-forward baseline run with n_estimators=300:
  - 月度重训（5年滚动窗口 + 3月验证窗口）
  - 每轮 MSE loss + 每10轮截面 Rank IC 泛化监控
  - 双曲线图：MSE curve + IC curve（loss_curve.png）
  - 完整回测指标（年化收益、最大回撤、Sharpe 等）

Usage:
    python scripts/run_baseline_300.py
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
    fetch_bars,
    fetch_benchmark,
    write_qlib_data,
    filter_tradeable_universe,
)
from app.quant_research.pipeline import (
    _log,
    _section,
    _step,
    _resolve_universe,
    _build_handler,
    run_backtest,
)
from app.quant_research.walk_forward import (
    _build_monthly_windows,
    _MonthConfig,
)

_REPO_DIR  = Path(__file__).parent.parent
_RUNS_DIR  = _REPO_DIR / "runs"
OUTPUT_DIR = _RUNS_DIR / "baseline_300"

LGB_PARAMS = {
    "objective":               "mse",
    "learning_rate":           0.05,
    "max_depth":               6,
    "num_leaves":              63,
    "colsample_bytree":        0.8879,
    "subsample":               0.8789,
    "lambda_l1":               205.6999,
    "lambda_l2":               580.9768,
    "num_threads":             4,
    "seed":                    42,
    "min_child_samples":       100,
    "feature_fraction_bynode": 0.8,
    "verbose":                 -1,
}
N_ESTIMATORS       = 300
IC_LOG_PERIOD      = 10   # compute Rank IC every N iters
WF_VALIDATION_MONTHS = 3  # 3-month validation window


# ── Rank IC helpers ────────────────────────────────────────────────────────────

def _cross_sectional_rank_ic(
    preds: np.ndarray,
    labels: np.ndarray,
    datetimes: np.ndarray,
) -> tuple[float, float]:
    """Mean cross-sectional Rank IC and ICIR over the validation window.

    Returns (mean_ic, icir). Uses vectorised rank correlation (Spearman).
    """
    ics: list[float] = []
    for dt in np.unique(datetimes):
        mask = datetimes == dt
        if mask.sum() < 5:
            continue
        p, l = preds[mask], labels[mask]
        # rank → 0-based rank (ties = average rank via argsort twice)
        rp = np.argsort(np.argsort(p)).astype(float)
        rl = np.argsort(np.argsort(l)).astype(float)
        rp -= rp.mean();  rl -= rl.mean()
        denom = np.linalg.norm(rp) * np.linalg.norm(rl)
        if denom < 1e-10:
            continue
        ics.append(float(np.dot(rp, rl) / denom))
    if not ics:
        return float("nan"), float("nan")
    arr = np.asarray(ics)
    mean_ic = float(arr.mean())
    icir    = float(mean_ic / arr.std()) if arr.std() > 1e-10 else float("nan")
    return mean_ic, icir


# ── Per-array extractor ────────────────────────────────────────────────────────

def _extract_arrays(
    dataset,
    valid_start: str,
    pred_start: str,
    pred_end: str,
) -> tuple[np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, pd.Index]:
    """Return X_tr, y_tr, X_va, y_va, X_te, valid_dates_array, test_index."""
    from qlib.data.dataset.handler import DataHandlerLP

    df_tr = dataset.prepare("train", col_set=["feature", "label"],
                             data_key=DataHandlerLP.DK_L)
    df_va = dataset.prepare("valid", col_set=["feature", "label"],
                             data_key=DataHandlerLP.DK_L)
    df_te = dataset.prepare("test",  col_set=["feature"],
                             data_key=DataHandlerLP.DK_I)

    X_tr = df_tr["feature"].values.astype(np.float32)
    y_tr = df_tr["label"].squeeze().values.astype(np.float32)
    X_va = df_va["feature"].values.astype(np.float32)
    y_va = df_va["label"].squeeze().values.astype(np.float32)
    X_te = df_te["feature"].values.astype(np.float32)

    # Build date array for cross-sectional IC (aligned with validation rows)
    va_dates_raw = df_va.index.get_level_values("datetime")
    va_dates = np.array([d.date() for d in pd.to_datetime(va_dates_raw)])

    mask_tr = ~np.isnan(y_tr) & np.isfinite(X_tr).all(axis=1)
    mask_va = ~np.isnan(y_va) & np.isfinite(X_va).all(axis=1)

    return (
        X_tr[mask_tr], y_tr[mask_tr],
        X_va[mask_va], y_va[mask_va],
        X_te,
        va_dates[mask_va],
        df_te.index,
    )


# ── Per-month trainer ──────────────────────────────────────────────────────────

def _train_month(
    month_label: str,
    X_tr, y_tr,
    X_va, y_va,
    va_dates: np.ndarray,
    log_lines: list[str],
) -> tuple[lgb.Booster, dict, list[tuple[int, float, float]]]:
    """Train one LightGBM booster; capture MSE + per-date Rank IC every N iters.

    Returns (booster, evals_result, ic_history).
    ic_history: list of (iter, mean_rank_ic, icir)
    """
    dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
    dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain, free_raw_data=False)

    evals_result: dict  = {}
    ic_history: list[tuple[int, float, float]] = []

    header = (f"  {'Iter':>5}  {'Train-MSE':>12}  {'Valid-MSE':>12}  "
              f"{'ΔValid':>10}  {'RankIC':>8}  {'ICIR':>7}")
    sep    = "  " + "-" * 66
    _log(f"\n{header}")
    _log(sep)
    log_lines += [
        f"## {month_label}  (train={len(X_tr):,}  valid={len(X_va):,}  "
        f"valid_dates={len(np.unique(va_dates))}  feat={X_tr.shape[1]})",
        header.strip(),
        sep.strip(),
    ]

    prev_valid: list[float] = [float("nan")]

    def _cb(env) -> None:
        i = env.iteration + 1
        tr_v = next(v for n, _, v, _ in env.evaluation_result_list if n == "train")
        va_v = next(v for n, _, v, _ in env.evaluation_result_list if n == "valid")
        delta = va_v - prev_valid[0] if not np.isnan(prev_valid[0]) else 0.0
        prev_valid[0] = va_v

        # Compute Rank IC every IC_LOG_PERIOD iters (expensive: predict on valid)
        if i % IC_LOG_PERIOD == 0 or i == 1 or i == N_ESTIMATORS:
            preds = env.model.predict(X_va)
            mean_ic, icir = _cross_sectional_rank_ic(preds, y_va, va_dates)
            ic_history.append((i, mean_ic, icir))
            ic_str  = f"{mean_ic:+8.4f}" if not np.isnan(mean_ic) else "     nan"
            icir_str = f"{icir:+7.3f}" if not np.isnan(icir) else "    nan"
        else:
            ic_str, icir_str = "        ", "       "

        line = (f"  {i:5d}  {tr_v:12.6f}  {va_v:12.6f}  {delta:+10.6f}"
                f"  {ic_str}  {icir_str}")
        log_lines.append(line.strip())

        if i == 1 or i % IC_LOG_PERIOD == 0 or i == N_ESTIMATORS:
            _log(line)

    booster = lgb.train(
        params=LGB_PARAMS,
        train_set=dtrain,
        num_boost_round=N_ESTIMATORS,
        valid_sets=[dtrain, dvalid],
        valid_names=["train", "valid"],
        callbacks=[lgb.record_evaluation(evals_result), _cb],
    )

    best_mse_iter  = int(np.argmin(evals_result["valid"]["l2"])) + 1
    best_mse       = float(min(evals_result["valid"]["l2"]))

    ic_vals = [ic for _, ic, _ in ic_history if not np.isnan(ic)]
    best_ic_iter, best_ic = max(
        ((it, abs(ic)) for it, ic, _ in ic_history if not np.isnan(ic)),
        key=lambda x: x[1],
        default=(0, float("nan")),
    )
    final_ic   = ic_history[-1][1] if ic_history else float("nan")
    final_icir = ic_history[-1][2] if ic_history else float("nan")

    _log(f"\n  ── {month_label} 小结 ──")
    _log(f"  Best Valid-MSE  : {best_mse:.6f} @ iter={best_mse_iter}")
    _log(f"  Final RankIC    : {final_ic:+.4f}  ICIR={final_icir:+.3f}")
    _log(f"  |RankIC| 最大   : {best_ic:.4f} @ iter={best_ic_iter}")
    log_lines += [
        f"  Best MSE={best_mse:.6f} @iter={best_mse_iter}  "
        f"FinalIC={final_ic:+.4f}  ICIR={final_icir:+.3f}",
        "",
    ]

    return booster, evals_result, ic_history


# ── Multi-month plot ───────────────────────────────────────────────────────────

def _plot_all(
    monthly_evals: list[dict],
    monthly_ic:    list[list[tuple[int, float, float]]],
    month_labels:  list[str],
) -> Path:
    """2-row × N-month grid: top=MSE, bottom=IC curve."""
    n   = len(monthly_evals)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 8), squeeze=False)

    for col, (ev, ic_hist, label) in enumerate(
            zip(monthly_evals, monthly_ic, month_labels)):

        tr    = ev["train"]["l2"]
        va    = ev["valid"]["l2"]
        iters = list(range(1, len(tr) + 1))
        best_mse_iter = int(np.argmin(va)) + 1

        # ── Row 0: MSE ──
        ax = axes[0][col]
        ax.plot(iters, tr, label="Train MSE", color="#1f77b4", linewidth=1.2)
        ax.plot(iters, va, label="Valid MSE", color="#ff7f0e", linewidth=1.2)
        ax.axvline(best_mse_iter, color="red", linestyle="--", alpha=0.5,
                   label=f"best={best_mse_iter}")
        ax.axhline(1.0, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)
        ax.set_title(f"{label}  MSE", fontsize=10)
        ax.set_xlabel("Iter", fontsize=9)
        ax.set_ylabel("MSE", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        # ── Row 1: Rank IC ──
        ax = axes[1][col]
        if ic_hist:
            ic_iters = [it for it, _, _ in ic_hist]
            ic_vals  = [ic for _, ic, _ in ic_hist]
            icir_vals = [icir for _, _, icir in ic_hist]
            ax.plot(ic_iters, ic_vals,   label="Mean RankIC",
                    color="#2ca02c", linewidth=1.2, marker="o", markersize=3)
            ax2 = ax.twinx()
            ax2.plot(ic_iters, icir_vals, label="ICIR",
                     color="#9467bd", linewidth=1.0, linestyle="--", marker="s",
                     markersize=2, alpha=0.7)
            ax2.set_ylabel("ICIR", fontsize=8, color="#9467bd")
            ax2.tick_params(axis="y", colors="#9467bd", labelsize=7)
            ax2.legend(fontsize=7, loc="upper right")
        ax.axhline(0,    color="gray",   linestyle=":",  alpha=0.4, linewidth=0.8)
        ax.axhline(-0.1, color="#d62728", linestyle="--", alpha=0.4, linewidth=0.8,
                   label="IC=±0.1")
        ax.axhline(+0.1, color="#d62728", linestyle="--", alpha=0.4, linewidth=0.8)
        ax.set_title(f"{label}  Valid Rank IC", fontsize=10)
        ax.set_xlabel("Iter", fontsize=9)
        ax.set_ylabel("Rank IC", fontsize=9, color="#2ca02c")
        ax.tick_params(axis="y", colors="#2ca02c", labelsize=7)
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        f"Walk-Forward LightGBM  n={N_ESTIMATORS}  valid={WF_VALIDATION_MONTHS}M"
        f"  |  MSE (top) + Rank IC (bottom)",
        fontsize=12,
    )
    plt.tight_layout()
    out = OUTPUT_DIR / "loss_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    cfg = RunConfig.from_json(str(_RUNS_DIR / "current" / "config.json"))

    run_id = f"baseline_300_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
    cfg.run_id    = run_id
    cfg.hypothesis = (
        f"Alpha158 + LightGBM {N_ESTIMATORS}树基准"
        f"（walk-forward，5年滚动，{WF_VALIDATION_MONTHS}月验证，IC监控）"
    )
    cfg.model_params.update({"n_estimators": N_ESTIMATORS})
    cfg.model_params.pop("early_stopping_rounds", None)
    cfg.wf_validation_months = WF_VALIDATION_MONTHS

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.to_json(str(OUTPUT_DIR / "config.json"))

    # ── Stage 0 ──────────────────────────────────────────────────────────
    _section("阶段 0 — 加载依赖")
    import qlib
    from qlib.data.dataset import DatasetH
    _log(f"  Qlib {qlib.__version__}  |  LightGBM {lgb.__version__}")

    QLIB_DATA_DIR = Path(
        os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")
    ).expanduser()

    # ── Stage 1: Data ─────────────────────────────────────────────────────
    _section("阶段 1 — 市场数据准备")
    DATA_START = "2016-01-01"
    DATA_END   = cfg.test_end

    universe_raw = _resolve_universe(cfg)
    _log(f"  股票池: {len(universe_raw)} 只")

    bars_dict: dict[str, pd.DataFrame] = {}
    t0 = time.time()
    for code in universe_raw:
        df = fetch_bars(code, DATA_START, DATA_END)
        if not df.empty and len(df) >= 200:
            bars_dict[code] = df
    _log(f"  加载 {len(bars_dict)}/{len(universe_raw)} 只  耗时 {time.time()-t0:.1f}s")

    bars_dict, excl = filter_tradeable_universe(
        bars_dict,
        filter_st=cfg.filter_st,
        filter_suspended=cfg.filter_suspended,
        filter_new_listing=cfg.filter_new_listing,
        min_price=cfg.min_price,
        min_avg_volume_m=cfg.min_avg_volume_m,
    )
    if sum(len(v) for v in excl.values()):
        _log(f"  P0 过滤后: {len(bars_dict)} 只")

    bench_df = fetch_benchmark(DATA_START, DATA_END)
    global_calendar, _ = write_qlib_data(bars_dict, bench_df, QLIB_DATA_DIR)
    _log(f"  日历: {len(global_calendar)} 个交易日")

    # ── Stage 2 ───────────────────────────────────────────────────────────
    _section("阶段 2 — Qlib 初始化")
    from qlib.constant import REG_CN
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
    _log("  Qlib 初始化完成")

    # ── Stage 3: Monthly windows ──────────────────────────────────────────
    _section(f"阶段 3 — 月度窗口（5年滚动 + {WF_VALIDATION_MONTHS}月验证）")
    monthly_windows = _build_monthly_windows(cfg)
    n_months = len(monthly_windows)
    _log(f"  预测期: {cfg.test_start} ~ {cfg.test_end}  共 {n_months} 个月")
    for w in monthly_windows:
        _log(f"  [{w['month_label']}]  "
             f"train: {w['effective_train_start']}~{w['month_train_end']}  "
             f"valid: {w['month_valid_start']}~{w['month_valid_end']}  "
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

    # ── Stage 4: Per-month train ───────────────────────────────────────────
    _section("阶段 4 — 逐月训练（MSE + Rank IC 监控）")

    monthly_preds:  list[pd.Series] = []
    monthly_evals:  list[dict]      = []
    monthly_ic:     list[list]      = []
    monthly_labels: list[str]       = []
    all_log_lines: list[str] = [
        f"# Walk-Forward Baseline {N_ESTIMATORS}  |  "
        f"{datetime.utcnow().isoformat()}Z",
        f"# lr={LGB_PARAMS['learning_rate']}  max_depth={LGB_PARAMS['max_depth']}"
        f"  num_leaves={LGB_PARAMS['num_leaves']}",
        f"# wf_rolling_years={cfg.wf_rolling_years}  "
        f"wf_validation_months={WF_VALIDATION_MONTHS}",
        f"# IC computed every {IC_LOG_PERIOD} iters (cross-sectional Spearman)",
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
        _log(f"  Valid : {month_valid_start} ~ {month_valid_end}  "
             f"（{WF_VALIDATION_MONTHS}个月）")
        _log(f"  Pred  : {pred_start} ~ {pred_end}")
        _log(f"{'='*65}")
        t_month = time.time()

        month_cfg = _MonthConfig(
            base=cfg,
            train_start=effective_train_start,
            train_end=month_train_end,
            test_end=pred_end,
        )
        handler = _build_handler(month_cfg, learn_proc, infer_proc)
        dataset = DatasetH(
            handler=handler,
            segments={
                "train": (effective_train_start, month_train_end),
                "valid": (month_valid_start,     month_valid_end),
                "test":  (pred_start,            pred_end),
            },
        )

        (X_tr, y_tr, X_va, y_va,
         X_te, va_dates, test_idx) = _extract_arrays(
            dataset, month_valid_start, pred_start, pred_end,
        )
        n_valid_dates = len(np.unique(va_dates))
        _log(f"  样本  train={len(X_tr):,}  valid={len(X_va):,}"
             f"  (≈{n_valid_dates}交易日)  test={len(X_te):,}  feat={X_tr.shape[1]}")

        booster, evals, ic_hist = _train_month(
            month_label, X_tr, y_tr, X_va, y_va, va_dates, all_log_lines,
        )

        pred_vals   = booster.predict(X_te)
        pred_series = pd.Series(pred_vals, index=test_idx, name="score")

        monthly_preds.append(pred_series)
        monthly_evals.append(evals)
        monthly_ic.append(ic_hist)
        monthly_labels.append(month_label)

        # Summary stats
        ic_vals   = [ic for _, ic, _ in ic_hist if not np.isnan(ic)]
        icir_vals = [icir for _, _, icir in ic_hist if not np.isnan(icir)]
        month_summaries.append({
            "month":              month_label,
            "train_n":            int(len(X_tr)),
            "valid_n":            int(len(X_va)),
            "valid_dates":        int(n_valid_dates),
            "train_start":        effective_train_start,
            "train_end":          month_train_end,
            "train_mse_final":    float(evals["train"]["l2"][-1]),
            "valid_mse_final":    float(evals["valid"]["l2"][-1]),
            "valid_mse_best":     float(min(evals["valid"]["l2"])),
            "best_mse_iter":      int(np.argmin(evals["valid"]["l2"])) + 1,
            "final_rank_ic":      float(ic_vals[-1]) if ic_vals else float("nan"),
            "final_icir":         float(icir_vals[-1]) if icir_vals else float("nan"),
            "mean_rank_ic":       float(np.mean(ic_vals)) if ic_vals else float("nan"),
            "elapsed_s":          round(time.time() - t_month, 1),
        })
        _log(f"\n  → 预测 {len(pred_series)} 条  耗时 {time.time()-t_month:.1f}s")

    # ── Stage 5: Loss log ─────────────────────────────────────────────────
    _section("阶段 5 — 保存 Loss + IC 日志")
    log_path = OUTPUT_DIR / "loss_log.txt"
    log_path.write_text("\n".join(all_log_lines), encoding="utf-8")
    _log(f"  Loss/IC 日志 → {log_path}  ({len(all_log_lines)} 行)")

    # ── Stage 6: Plot ─────────────────────────────────────────────────────
    _section("阶段 6 — 绘制 MSE + Rank IC 双曲线图")
    curve_path = _plot_all(monthly_evals, monthly_ic, monthly_labels)
    _log(f"  曲线图 → {curve_path}")

    # ── Stage 7: Merge predictions ────────────────────────────────────────
    _section("阶段 7 — 合并月度预测")
    pred = pd.concat(monthly_preds)
    if pred.index.duplicated().any():
        raise RuntimeError(f"{pred.index.duplicated().sum()} 条重复时间戳")
    dates = pred.index.get_level_values("datetime")
    _log(f"  合并: {len(pred):,} 条  {dates.min().date()} ~ {dates.max().date()}")

    # ── Stage 8: Backtest ─────────────────────────────────────────────────
    public_metrics = run_backtest(cfg, pred, OUTPUT_DIR)

    # ── Summary ───────────────────────────────────────────────────────────
    _section("═══  Walk-Forward 基准结果汇总（n=300，3月验证）  ═══")
    _log(f"\n  回测指标（{cfg.test_start} ~ {cfg.test_end}）")
    _log(f"  {'年化收益率':<24} {public_metrics['annualized_return']:>+10.2%}")
    _log(f"  {'最大回撤':<24} {public_metrics['max_drawdown']:>10.2%}")
    _log(f"  {'夏普比率':<24} {public_metrics['sharpe_ratio']:>10.3f}")
    _log(f"  {'信息比率（IR）':<24} {public_metrics['information_ratio']:>10.3f}")
    _log(f"  {'日胜率（vs 基准）':<24} {public_metrics['win_rate']:>10.1%}")

    _log(f"\n  逐月训练 Loss + IC")
    _log(f"  {'月份':<10} {'TrainMSE':>10} {'ValidMSE':>10} "
         f"{'BestIter':>9} {'FinalIC':>9} {'ICIR':>8} {'耗时':>7}")
    _log("  " + "-" * 68)
    for s in month_summaries:
        _log(f"  {s['month']:<10} {s['train_mse_final']:>10.6f} "
             f"{s['valid_mse_final']:>10.6f} {s['best_mse_iter']:>9d} "
             f"{s['final_rank_ic']:>+9.4f} {s['final_icir']:>+8.3f} "
             f"{s['elapsed_s']:>6.1f}s")

    _log(f"\n  输出")
    _log(f"    Loss+IC 日志: {log_path}")
    _log(f"    曲线图      : {curve_path}")
    _log(f"    回测报告    : {public_metrics['report_path']}")

    summary = {
        **public_metrics,
        "run_id":              run_id,
        "n_estimators":        N_ESTIMATORS,
        "wf_validation_months": WF_VALIDATION_MONTHS,
        "n_months":            n_months,
        "month_summaries":     month_summaries,
        "loss_log":            str(log_path),
        "loss_curve":          str(curve_path),
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _log(f"    汇总 JSON   : {OUTPUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
