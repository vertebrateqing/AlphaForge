#!/usr/bin/env python3
"""Single-config walk-forward run: train until train-loss converges.

Convergence: Δ_window / loss_current < REL_THRESHOLD (relative criterion).
No early stopping on validation. No fixed round budget.

Usage:
    python scripts/run_one_config.py --name high_lr
"""
from __future__ import annotations

import argparse, json, os, sys, time, warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import lightgbm as lgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.quant_research.config import RunConfig
from app.quant_research.pipeline import (
    _log, _section, _build_handler, run_backtest,
)
from app.quant_research.walk_forward import _build_monthly_windows, _MonthConfig

_REPO_DIR  = Path(__file__).parent.parent
_RUNS_DIR  = _REPO_DIR / "runs"

# ── Convergence params ────────────────────────────────────────────────────────
CONV_WINDOW     = 50      # rolling window (iters) for convergence check
CONV_REL_THR    = 0.002   # stop when Δ_window / current_loss < 0.2%
MAX_ITERS       = 2000    # hard ceiling
LOG_PERIOD      = 50      # print every N iters


# ── Convergence callback ──────────────────────────────────────────────────────

class ConvergenceCallback:
    def __init__(self, window: int, rel_thr: float, log_period: int,
                 log_lines: list[str]) -> None:
        self.window, self.rel_thr = window, rel_thr
        self.log_period = log_period
        self.log_lines  = log_lines
        self.losses: list[float] = []
        self.converged_at: int | None = None

    def __call__(self, env) -> None:
        i   = env.iteration + 1
        tr  = next(v for n, _, v, _ in env.evaluation_result_list if n == "train")
        self.losses.append(tr)

        if i >= self.window:
            delta    = self.losses[-self.window] - tr
            rel      = delta / tr
            converge = rel < self.rel_thr
        else:
            rel, converge = float("nan"), False

        line = f"  {i:5d}  mse={tr:.6f}  Δ{self.window}/mse={rel:+.5f}"
        if converge:
            line += "  ← CONVERGED"
        self.log_lines.append(line.strip())

        if i == 1 or i % self.log_period == 0 or converge:
            _log(line)

        if converge:
            self.converged_at = i
            raise lgb.callback.EarlyStopException(i - 1, [(tr, False)])


# ── Data extraction ───────────────────────────────────────────────────────────

def _extract(dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Index]:
    from qlib.data.dataset.handler import DataHandlerLP
    df_tr = dataset.prepare("train", col_set=["feature","label"],
                             data_key=DataHandlerLP.DK_L)
    df_te = dataset.prepare("test",  col_set=["feature"],
                             data_key=DataHandlerLP.DK_I)
    X = df_tr["feature"].values.astype(np.float32)
    y = df_tr["label"].squeeze().values.astype(np.float32)
    Xt = df_te["feature"].values.astype(np.float32)
    mask = ~np.isnan(y) & np.isfinite(X).all(axis=1)
    return X[mask], y[mask], Xt, df_te.index


# ── Plot ──────────────────────────────────────────────────────────────────────

def _plot(monthly_losses: list[list[float]],
          conv_iters: list[int | None],
          month_labels: list[str],
          cfg_label: str,
          out_dir: Path) -> Path:
    n = len(monthly_losses)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4), squeeze=False)
    for col, (losses, ci, label) in enumerate(
            zip(monthly_losses, conv_iters, month_labels)):
        ax = axes[0][col]
        ax.plot(range(1, len(losses)+1), losses, color="#1f77b4", lw=1.2)
        if ci:
            ax.axvline(ci, color="red", ls="--", alpha=0.7, label=f"収束@{ci}")
            ax.legend(fontsize=8)
        ax.set_title(f"{label}\n({'✅ ' + str(ci) + '轮' if ci else '⚠ 未收敛'})", fontsize=9)
        ax.set_xlabel("Iter"); ax.set_ylabel("Train MSE")
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"{cfg_label}\nwindow={CONV_WINDOW}  rel_thr={CONV_REL_THR}", fontsize=11)
    plt.tight_layout()
    out = out_dir / "loss_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Config name (subfolder under runs/grid/)")
    args = ap.parse_args()

    out_dir = _RUNS_DIR / "grid" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_file = out_dir / "lgb_params.json"
    params   = json.loads(cfg_file.read_text())
    label    = params.pop("_label", args.name)
    params.setdefault("objective",   "mse")
    params.setdefault("num_threads", 4)
    params.setdefault("seed",        42)
    params.setdefault("verbose",     -1)

    run_cfg = RunConfig.from_json(str(_RUNS_DIR / "current" / "config.json"))
    run_cfg.run_id    = f"grid_{args.name}_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
    run_cfg.hypothesis = f"Grid search: {label}"

    # ── Init Qlib (data already written by launcher) ──────────────────────
    import qlib; from qlib.constant import REG_CN; from qlib.data.dataset import DatasetH
    QLIB_DATA_DIR = Path(
        os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")
    ).expanduser()
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)

    _section(f"Config: {label}")
    _log(f"  Params: {json.dumps(params, ensure_ascii=False)}")
    _log(f"  Convergence: window={CONV_WINDOW}  rel_thr={CONV_REL_THR}  max={MAX_ITERS}")

    monthly_windows = _build_monthly_windows(run_cfg)
    _log(f"  Walk-forward: {len(monthly_windows)} months"
         f"  {run_cfg.test_start} ~ {run_cfg.test_end}")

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

    monthly_preds:  list[pd.Series]    = []
    monthly_losses: list[list[float]]  = []
    conv_iters:     list[int | None]   = []
    month_labels:   list[str]          = []
    all_log:        list[str]          = [
        f"# Config: {label}",
        f"# Params: {json.dumps(params)}",
        f"# Convergence: window={CONV_WINDOW}  rel_thr={CONV_REL_THR}",
        "",
    ]
    summaries: list[dict] = []

    for idx, w in enumerate(monthly_windows, 1):
        ml        = w["month_label"]
        ts, te    = w["effective_train_start"], w["month_train_end"]
        ps, pe    = w["pred_start"],            w["pred_end"]

        _log(f"\n{'─'*60}")
        _log(f"  [{idx}/{len(monthly_windows)}] {ml}  train:{ts}~{te}  pred:{ps}~{pe}")
        t0 = time.time()

        mc = _MonthConfig(base=run_cfg, train_start=ts, train_end=te, test_end=pe)
        handler = _build_handler(mc, learn_proc, infer_proc)
        dataset = DatasetH(
            handler=handler,
            segments={"train": (ts, te), "test": (ps, pe)},
        )

        X_tr, y_tr, X_te, test_idx = _extract(dataset)
        _log(f"  train={len(X_tr):,}  test={len(X_te):,}  feat={X_tr.shape[1]}")

        dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        month_log: list[str] = [f"## {ml}  train_n={len(X_tr):,}"]
        cb = ConvergenceCallback(CONV_WINDOW, CONV_REL_THR, LOG_PERIOD, month_log)
        evals: dict = {}

        try:
            booster = lgb.train(
                params=params,
                train_set=dtrain,
                num_boost_round=MAX_ITERS,
                valid_sets=[dtrain], valid_names=["train"],
                callbacks=[lgb.record_evaluation(evals), cb],
            )
            ci, msg = None, f"⚠ 达到上限 {MAX_ITERS} 轮未收敛"
        except lgb.callback.EarlyStopException:
            ci, msg = cb.converged_at, f"✅ 收敛于 iter={cb.converged_at}"

        losses = evals["train"]["l2"]
        _log(f"  {msg}  mse={losses[-1]:.6f}  耗时 {time.time()-t0:.1f}s")

        all_log += month_log + [
            f"  Result: {msg}  final_mse={losses[-1]:.6f}", ""]

        pred_vals   = booster.predict(X_te)
        pred_series = pd.Series(pred_vals, index=test_idx, name="score")

        monthly_preds.append(pred_series)
        monthly_losses.append(losses)
        conv_iters.append(ci)
        month_labels.append(ml)
        summaries.append({
            "month":      ml,
            "converged":  ci is not None,
            "conv_iter":  ci,
            "iters_used": len(losses),
            "mse_start":  float(losses[0]),
            "mse_final":  float(losses[-1]),
            "elapsed_s":  round(time.time()-t0, 1),
        })

    # ── Save log ──────────────────────────────────────────────────────────
    (out_dir / "loss_log.txt").write_text("\n".join(all_log), encoding="utf-8")

    # ── Plot ──────────────────────────────────────────────────────────────
    curve = _plot(monthly_losses, conv_iters, month_labels, label, out_dir)

    # ── Backtest ──────────────────────────────────────────────────────────
    pred = pd.concat(monthly_preds)
    if pred.index.duplicated().any():
        raise RuntimeError("重复时间戳")
    public = run_backtest(run_cfg, pred, out_dir)

    # ── Summary ───────────────────────────────────────────────────────────
    _section(f"═ {label} 回测结果 ═")
    conv_count = sum(1 for s in summaries if s["converged"])
    _log(f"  收敛: {conv_count}/{len(summaries)} 个月")
    _log(f"  {'月份':<10} {'iters':>7} {'收敛?':>6} {'mse起':>10} {'mse末':>10} {'耗时':>7}")
    _log("  " + "─"*55)
    for s in summaries:
        conv_str = f"✅{s['conv_iter']}" if s["converged"] else "✗"
        _log(f"  {s['month']:<10} {s['iters_used']:>7d} {conv_str:>6}  "
             f"{s['mse_start']:>10.6f}  {s['mse_final']:>10.6f}  {s['elapsed_s']:>6.1f}s")
    _log(f"\n  年化收益: {public['annualized_return']:+.2%}  "
         f"Sharpe: {public['sharpe_ratio']:.3f}  "
         f"MaxDD: {public['max_drawdown']:.2%}  "
         f"IR: {public['information_ratio']:.3f}")

    result = {
        **public,
        "config_name":    args.name,
        "label":          label,
        "params":         params,
        "conv_window":    CONV_WINDOW,
        "conv_rel_thr":   CONV_REL_THR,
        "month_summaries": summaries,
        "loss_curve":     str(curve),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"\n  结果: {out_dir / 'result.json'}")


if __name__ == "__main__":
    main()
