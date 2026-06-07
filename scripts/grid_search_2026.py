#!/usr/bin/env python3
"""Grid search topk/n_drop for 2026-01~05 period using saved checkpoints.

Usage:
    python scripts/grid_search_2026.py
"""
from __future__ import annotations
import os, sys, warnings, json
warnings.filterwarnings("ignore")
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent / "backend"))

import numpy as np
import pandas as pd
from pathlib import Path


def run_bt(pred, topk: int, n_drop: int, account: float,
           qlib_backtest, EXCHANGE_KWARGS) -> dict | None:
    try:
        pmd, _ = qlib_backtest(
            executor={
                "class": "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
            },
            strategy={
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy.signal_strategy",
                "kwargs": {"signal": pred, "topk": topk, "n_drop": n_drop},
            },
            start_time="2026-01-01",
            end_time="2026-05-31",
            account=account,
            benchmark="SH000300",
            exchange_kwargs=EXCHANGE_KWARGS,
        )
        p1d = pmd["1day"]
        port = p1d[0] if isinstance(p1d, tuple) else p1d
        if port is None or port.empty:
            return None

        excess = port["return"] - port["bench"]
        cr = (1 + port["return"]).cumprod()
        ann = float(port["return"].mean()) * 252
        vol = float(port["return"].std()) * (252 ** 0.5)
        shp = ann / vol if vol > 1e-10 else 0.0
        mdd = float(((cr - cr.cummax()) / cr.cummax()).min())
        ann_exc = float(excess.mean()) * 252
        exc_vol = float(excess.std()) * (252 ** 0.5)
        ir  = ann_exc / exc_vol if exc_vol > 1e-10 else 0.0
        win = float((port["return"] > port["bench"]).mean())
        cum = float(cr.iloc[-1] - 1)
        return {
            "ann": ann, "shp": shp, "mdd": mdd, "ir": ir,
            "win": win, "cum": cum,
            "final": float(account) * cr.iloc[-1],
        }
    except Exception as e:
        print(f"    ERROR topk={topk} n_drop={n_drop}: {e}", file=sys.stderr)
        return None


def main():
    # ── Load 2026 checkpoints ─────────────────────────────────────────────────
    CKPT_DIR = Path("runs/baseline_alpha158_2021_2026/checkpoints")
    files = sorted(CKPT_DIR.glob("pred_06[1-5]*.parquet"))
    assert files, "No 2026 checkpoints found. Run parallel training first."
    pred = pd.concat([pd.read_parquet(f)["score"] for f in files])
    print(f"Checkpoints: {len(files)} months  rows={len(pred)}")

    # ── Qlib init (once) ──────────────────────────────────────────────────────
    import qlib
    from qlib.constant import REG_CN
    from qlib.backtest import backtest as qlib_backtest

    QLIB_DIR = Path("~/.qlib/qlib_data/cn_data").expanduser()
    qlib.init(provider_uri=str(QLIB_DIR), region=REG_CN)
    print("Qlib initialized\n")

    EXCHANGE_KWARGS = {
        "limit_threshold": 0.095,
        "deal_price":      "open",
        "open_cost":       0.0005,
        "close_cost":      0.0010,
        "min_cost":        5,
    }

    TOPK_LIST  = [5, 8, 10, 12, 15, 20, 25, 30]
    NDROP_LIST = [2, 3, 5, 7, 10]

    all_results: dict[str, list] = {}

    for cap_name, account in [("100k", 100_000), ("10M", 10_000_000)]:
        print(f"{'='*65}")
        print(f"  资金规模: {cap_name}（account={account:,}）")
        print(f"{'='*65}")
        hdr = f"{'topk':>5} {'n_drop':>7} {'ann_ret':>9} {'sharpe':>8} {'mdd':>8} {'cum':>8}"
        if cap_name == "100k":
            hdr += f" {'final(元)':>12}"
        print(hdr)
        print("-" * (65 if cap_name == "100k" else 53))

        results = []
        for topk in TOPK_LIST:
            for n_drop in NDROP_LIST:
                if n_drop >= topk:
                    continue
                m = run_bt(pred, topk, n_drop, account, qlib_backtest, EXCHANGE_KWARGS)
                if m:
                    row = f"{topk:>5} {n_drop:>7} {m['ann']:>+9.2%} {m['shp']:>8.3f} {m['mdd']:>8.2%} {m['cum']:>+8.2%}"
                    if cap_name == "100k":
                        row += f" {m['final']:>12,.0f}"
                    print(row)
                    results.append({"topk": topk, "n_drop": n_drop, **m})
                else:
                    print(f"{topk:>5} {n_drop:>7}  FAILED")

        all_results[cap_name] = results

        if results:
            best_s = max(results, key=lambda x: x["shp"])
            best_a = max(results, key=lambda x: x["ann"])
            print(f"\n  ★ 最高Sharpe: topk={best_s['topk']}, n_drop={best_s['n_drop']}"
                  f" → ann={best_s['ann']:+.2%}, sharpe={best_s['shp']:.3f}, mdd={best_s['mdd']:.2%}")
            print(f"  ★ 最高年化:   topk={best_a['topk']}, n_drop={best_a['n_drop']}"
                  f" → ann={best_a['ann']:+.2%}, sharpe={best_a['shp']:.3f}")
            if cap_name == "100k":
                best_f = max(results, key=lambda x: x["final"])
                print(f"  ★ 最高终值:   topk={best_f['topk']}, n_drop={best_f['n_drop']}"
                      f" → final={best_f['final']:,.0f}元 (cum={best_f['cum']:+.2%})")
        print()

    # Save
    out = Path("runs/grid_search_2026")
    out.mkdir(exist_ok=True)
    (out / "grid_results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False))
    print(f"Results saved to runs/grid_search_2026/grid_results.json")


if __name__ == "__main__":
    main()
