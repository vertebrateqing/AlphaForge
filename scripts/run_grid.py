#!/usr/bin/env python3
"""Parallel grid: 3 LightGBM configs, each trains until train-loss converges.

Phase 1 (sequential): data prep + Qlib binary write (shared)
Phase 2 (parallel):   3 subprocess workers, each writes to runs/grid/{name}/

Usage:
    python scripts/run_grid.py
"""
from __future__ import annotations

import json, os, subprocess, sys, time, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

_REPO_DIR = Path(__file__).parent.parent
_RUNS_DIR = _REPO_DIR / "runs"

# ── Grid configs ──────────────────────────────────────────────────────────────
# Based on experiment findings:
#   n=300 (lr=0.05, heavy reg)  → Sharpe=0.729  underfitting
#   n=2000 (lr=0.05, heavy reg) → Sharpe=1.202  still not converged
# Hypothesis: lighter reg converges faster and generalises better.
# 3 points in (lr, regularization) space:

GRID = [
    {
        "_name":  "high_lr",
        "_label": "高LR轻正则 (lr=0.10, λ1=5, λ2=10, leaves=127)",
        # High lr → fast convergence; light reg → lower train-loss floor
        "learning_rate":           0.10,
        "num_leaves":              127,
        "max_depth":               6,
        "lambda_l1":               5.0,
        "lambda_l2":               10.0,
        "min_child_samples":       50,
        "colsample_bytree":        0.8,
        "subsample":               0.8,
        "feature_fraction_bynode": 0.8,
    },
    {
        "_name":  "mid_lr",
        "_label": "中LR中正则 (lr=0.05, λ1=30, λ2=60, leaves=63)",
        # Reduced regularization vs current (λ1=205, λ2=580) for faster convergence
        "learning_rate":           0.05,
        "num_leaves":              63,
        "max_depth":               6,
        "lambda_l1":               30.0,
        "lambda_l2":               60.0,
        "min_child_samples":       80,
        "colsample_bytree":        0.8879,
        "subsample":               0.8789,
        "feature_fraction_bynode": 0.8,
    },
    {
        "_name":  "low_lr",
        "_label": "低LR深树 (lr=0.02, λ1=20, λ2=40, depth=8)",
        # Low lr + lighter reg: precise convergence, deeper trees for capacity
        "learning_rate":           0.02,
        "num_leaves":              63,
        "max_depth":               8,
        "lambda_l1":               20.0,
        "lambda_l2":               40.0,
        "min_child_samples":       100,
        "colsample_bytree":        0.8,
        "subsample":               0.8,
        "feature_fraction_bynode": 0.8,
    },
]


def ts() -> str:
    return time.strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


# ── Phase 1: data prep (sequential, shared across all workers) ────────────────

def data_prep() -> None:
    log("=" * 60)
    log("  Phase 1 — 数据准备（共享，单次执行）")
    log("=" * 60)

    from app.quant_research.config import RunConfig
    from app.quant_research.data import (
        fetch_bars, fetch_benchmark, write_qlib_data, filter_tradeable_universe,
    )
    from app.quant_research.pipeline import _resolve_universe

    cfg = RunConfig.from_json(str(_RUNS_DIR / "current" / "config.json"))
    universe = _resolve_universe(cfg)
    log(f"  股票池: {len(universe)} 只")

    bars: dict = {}
    for code in universe:
        from app.quant_research.data import fetch_bars as fb
        df = fb(code, "2016-01-01", cfg.test_end)
        if not df.empty and len(df) >= 200:
            bars[code] = df
    log(f"  加载 {len(bars)}/{len(universe)} 只")

    bars, _ = filter_tradeable_universe(
        bars, filter_st=cfg.filter_st, filter_suspended=cfg.filter_suspended,
        filter_new_listing=cfg.filter_new_listing,
        min_price=cfg.min_price, min_avg_volume_m=cfg.min_avg_volume_m,
    )
    bench = fetch_benchmark("2016-01-01", cfg.test_end)

    QLIB_DIR = Path(
        os.environ.get("QLIB_DATA_DIR", "~/.qlib/qlib_data/cn_data")
    ).expanduser()
    cal, _ = write_qlib_data(bars, bench, QLIB_DIR)
    log(f"  Qlib binary 写入完成  日历 {len(cal)} 个交易日")
    return str(QLIB_DIR)


# ── Phase 2: parallel workers ─────────────────────────────────────────────────

def run_worker(name: str) -> dict:
    """Run one config in a subprocess; return result dict when done."""
    out_dir  = _RUNS_DIR / "grid" / name
    log_path = out_dir / "stdout.log"

    log(f"  [{name}] 启动子进程...")
    t0 = time.time()

    with open(log_path, "w") as fh:
        proc = subprocess.run(
            [sys.executable, str(_REPO_DIR / "scripts" / "run_one_config.py"),
             "--name", name],
            stdout=fh, stderr=subprocess.STDOUT,
            cwd=str(_REPO_DIR),
            env={**os.environ, "MLFLOW_ALLOW_FILE_STORE": "true"},
        )

    elapsed = time.time() - t0
    ok = proc.returncode == 0

    result_path = out_dir / "result.json"
    if ok and result_path.exists():
        r = json.loads(result_path.read_text())
        log(f"  [{name}] ✅ 完成  {elapsed/60:.1f}min  "
            f"Sharpe={r['sharpe_ratio']:.3f}  "
            f"Ann={r['annualized_return']:+.2%}  "
            f"IR={r['information_ratio']:.3f}")
        return {"name": name, "ok": True, "elapsed": elapsed, **r}
    else:
        # Show last few lines of log on failure
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8").strip().split("\n")[-10:]
            log(f"  [{name}] ❌ 失败 (exit={proc.returncode})")
            for line in tail:
                log(f"    {line}")
        return {"name": name, "ok": False, "elapsed": elapsed}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    t_start = time.time()

    # Write config files
    for cfg in GRID:
        name    = cfg["_name"]
        label   = cfg["_label"]
        out_dir = _RUNS_DIR / "grid" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        params  = {k: v for k, v in cfg.items() if not k.startswith("_")}
        params["_label"] = label
        (out_dir / "lgb_params.json").write_text(
            json.dumps(params, indent=2, ensure_ascii=False))

    log("=" * 60)
    log("  Grid 配置")
    log("=" * 60)
    for cfg in GRID:
        log(f"  [{cfg['_name']:12s}] {cfg['_label']}")
    print()

    # Phase 1: data prep
    data_prep()
    print()

    # Phase 2: parallel training
    log("=" * 60)
    log(f"  Phase 2 — 并行训练（{len(GRID)} 个配置）")
    log("=" * 60)

    names = [cfg["_name"] for cfg in GRID]
    results = []
    with ThreadPoolExecutor(max_workers=len(GRID)) as ex:
        futures = {ex.submit(run_worker, n): n for n in names}
        for fut in as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: -r.get("sharpe_ratio", -999))

    # ── Final comparison table ────────────────────────────────────────────
    print()
    log("=" * 70)
    log("  最终结果对比")
    log("=" * 70)
    log(f"  {'配置':<14} {'Ann Ret':>8} {'Sharpe':>7} {'MaxDD':>7} "
        f"{'IR':>7} {'胜率':>6} {'耗时':>8}")
    log("  " + "─" * 65)
    for r in results:
        if not r["ok"]:
            log(f"  {r['name']:<14} ❌ 运行失败")
            continue
        n_conv = sum(1 for s in r.get("month_summaries", []) if s.get("converged"))
        n_tot  = len(r.get("month_summaries", []))
        log(f"  {r['name']:<14} "
            f"{r['annualized_return']:>+8.2%} "
            f"{r['sharpe_ratio']:>7.3f} "
            f"{r['max_drawdown']:>7.2%} "
            f"{r['information_ratio']:>+7.3f} "
            f"{r['win_rate']:>6.1%} "
            f"{r['elapsed']/60:>7.1f}m  "
            f"(收敛{n_conv}/{n_tot}月)")
    log(f"\n  基准 (n=300, 原始超参):  Ann=+10.84%  Sharpe=0.729  IR=-0.478")
    log(f"  基准 (n=2000,未收敛):    Ann=+18.05%  Sharpe=1.202  IR=+0.262")
    log(f"\n  总耗时: {(time.time()-t_start)/60:.1f} 分钟")
    log(f"  详细日志: runs/grid/{{name}}/stdout.log")
    log(f"  Loss曲线: runs/grid/{{name}}/loss_curve.png")

    # Save combined summary
    (_RUNS_DIR / "grid" / "comparison.json").write_text(
        json.dumps({"results": results,
                    "baselines": {"n300": {"sharpe": 0.729, "ann": 0.1084, "ir": -0.478},
                                  "n2000": {"sharpe": 1.202, "ann": 0.1805, "ir": 0.262}}},
                   indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
