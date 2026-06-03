#!/usr/bin/env python3
"""Evaluate Qlib DSL factor expressions via IC metrics.

QuantAlpha step 3 (factor_calculate/factor_backtest lite):
Given factor expressions proposed by Claude, compute IC/ICIR/RankIC/RankICIR
against forward returns using the TRAIN+VALID period only.

Usage:
    python scripts/eval_factors.py \
        --config runs/current/config.json \
        --factors '["Ref($close,-5)/Mean($volume,20)", "Mean($close,5)/Mean($close,20)-1"]' \
        --hypothesis "Short-term momentum with volume adjustment" \
        --phase original

Output:
    Prints an IC table to stdout.
    Writes results to runs/current/factor_eval.json
    Adds accepted factors (rank_icir > threshold) to runs/factor_library.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.quant_research.config import RunConfig
from app.quant_research.data import to_qlib_sym
from app.quant_research.factor_mining import evaluate_factors
from app.quant_research.factor_library import FactorLibrary, make_entry

_RUNS_DIR = Path(__file__).parent.parent / "runs"
_RANK_ICIR_THRESHOLD = 0.1  # Minimum |RankICIR| to accept a factor into library


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate factor expressions via IC")
    parser.add_argument("--config",    required=True, help="Path to RunConfig JSON")
    parser.add_argument("--factors",   required=True, help="JSON array of Qlib DSL expressions")
    parser.add_argument("--hypothesis", default="", help="Market hypothesis that generated these factors")
    parser.add_argument("--phase",     default="original", help="Evolution phase: original|mutation|crossover")
    parser.add_argument("--trajectory-id", default="", help="Trajectory ID for lineage tracking")
    parser.add_argument("--out-dir",   default="runs/current", help="Directory to write factor_eval.json")
    args = parser.parse_args()

    cfg = RunConfig.from_json(args.config)
    try:
        expressions: list[str] = json.loads(args.factors)
    except json.JSONDecodeError as exc:
        print(f"ERROR: --factors must be a valid JSON array of strings.", file=sys.stderr)
        print(f"  Got: {args.factors!r}", file=sys.stderr)
        print(f"  {exc}", file=sys.stderr)
        sys.exit(1)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve instruments from config cache
    instruments = [to_qlib_sym(c) for c in cfg.universe_codes] if cfg.universe_codes else []
    if not instruments:
        print("ERROR: universe_codes empty — run pipeline.run() first to populate Qlib data", file=sys.stderr)
        sys.exit(1)

    print(f"\nEvaluating {len(expressions)} factor expression(s)...")
    print(f"IC period: {cfg.train_start} ~ {cfg.valid_end}  (train+valid only)")
    print(f"Label: {cfg.label_expr}\n")

    results = evaluate_factors(
        expressions=expressions,
        instruments=instruments,
        train_start=cfg.train_start,
        valid_end=cfg.valid_end,
        label_expr=cfg.label_expr,
    )

    # Print table
    print(f"{'Expression':<50} {'IC':>8} {'ICIR':>8} {'RankIC':>8} {'RankICIR':>10} {'Days':>6} {'Status':>8}")
    print("-" * 105)
    accepted: list[dict] = []
    for r in results:
        expr_short = r["expression"][:48]
        if r.get("error"):
            status = "ERROR"
        elif abs(r["rank_icir"]) >= _RANK_ICIR_THRESHOLD:
            status = "ACCEPT"
            accepted.append(r)
        else:
            status = "REJECT"
        print(f"{expr_short:<50} {r['ic']:>8.4f} {r['icir']:>8.3f} {r['rank_ic']:>8.4f} "
              f"{r['rank_icir']:>10.3f} {r['n_days']:>6} {status:>8}")

    print(f"\nAccepted: {len(accepted)}/{len(results)} (|RankICIR| >= {_RANK_ICIR_THRESHOLD})")

    # Write factor_eval.json
    eval_output = {
        "config": args.config,
        "hypothesis": args.hypothesis,
        "phase": args.phase,
        "trajectory_id": args.trajectory_id,
        "threshold": _RANK_ICIR_THRESHOLD,
        "results": results,
        "accepted_count": len(accepted),
    }
    eval_path = out_dir / "factor_eval.json"
    eval_path.write_text(json.dumps(eval_output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults written to: {eval_path}")

    # Add accepted factors to library
    library = FactorLibrary(_RUNS_DIR / "factor_library.json")
    added = 0
    for r in accepted:
        entry = make_entry(
            expression=r["expression"],
            hypothesis=args.hypothesis,
            phase=args.phase,
            metrics=r,
            trajectory_id=args.trajectory_id,
        )
        if library.add(entry):
            added += 1
            print(f"  -> Added to library: {r['expression'][:60]}")
    if added:
        print(f"\nFactor library now has {library.total()} factors.")

    # Print best factors from library for reference
    best = library.get_best(n=5, metric="rank_icir")
    if best:
        print("\nTop-5 library factors by |RankICIR|:")
        for i, e in enumerate(best, 1):
            print(f"  {i}. RankICIR={e.rank_icir:+.3f}  {e.expression[:60]}")


if __name__ == "__main__":
    main()
