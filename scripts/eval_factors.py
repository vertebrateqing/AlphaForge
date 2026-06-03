#!/usr/bin/env python3
"""Evaluate Qlib DSL factor expressions via cross-regime IC metrics.

Direction 1 implementation: factors must show consistent IC in BOTH bull and
bear market periods to be accepted. This ensures the factor library contains
regime-robust signals rather than regime-specific patterns.

Acceptance criteria (ALL must be met):
  1. |RankICIR| >= FULL_PERIOD_THRESHOLD (0.1) over full train+valid period
  2. |RankICIR| >= REGIME_THRESHOLD (0.05) in bull market periods
  3. |RankICIR| >= REGIME_THRESHOLD (0.05) in bear market periods
  4. Same IC direction in bull and bear (consistently contrarian or momentum)
  5. Backtest gate: combined mode must beat Alpha158 baseline Sharpe

Usage:
    python scripts/eval_factors.py \\
        --config runs/current/config.json \\
        --factors '["Corr($close,$volume,10)", "Mean($close,5)/Mean($close,20)-1"]' \\
        --hypothesis "Price-volume correlation signal" \\
        --phase original
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.quant_research.config import RunConfig
from app.quant_research.data import to_qlib_sym
from app.quant_research.factor_mining import evaluate_factors, evaluate_factors_cross_regime
from app.quant_research.factor_library import FactorLibrary, make_entry, FactorEntry

_RUNS_DIR      = Path(__file__).parent.parent / "runs"
_FULL_THRESHOLD  = 0.1   # |RankICIR| over full period
_REGIME_THRESHOLD = 0.05  # |RankICIR| in each individual regime
_BACKTEST_TRIGGER = 3     # Run backtest gate when library reaches this size


def _run_backtest(config_path: str, factor_source: str, custom_exprs: list[str]) -> dict:
    """Run pipeline.run() with given factor_source and return metrics dict."""
    cfg = json.load(open(config_path))
    cfg["factor_source"] = factor_source
    cfg["custom_factor_exprs"] = custom_exprs
    tmp_cfg = str(_RUNS_DIR / "current" / "_eval_backtest_cfg.json")
    json.dump(cfg, open(tmp_cfg, "w"), indent=2, ensure_ascii=False)

    r = subprocess.run(
        [sys.executable, str(Path(__file__).parent / "run.py"), "--config", tmp_cfg],
        capture_output=True, text=True,
        cwd=str(Path(__file__).parent.parent),
    )
    # Read metrics written by pipeline
    metrics_path = _RUNS_DIR / "current" / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text())
    return {}


def _backtest_gate(config_path: str, library: FactorLibrary,
                   newly_added_ids: list[str]) -> bool:
    """Gate: combined mode must beat Alpha158 baseline Sharpe.

    If it doesn't, remove the newly added factors from the library.
    Returns True if the gate passes, False if factors were rolled back.
    """
    print("\n" + "─"*60)
    print(f"  Backtest gate: testing {library.total()} factors in combined mode...")

    exprs = library.export_expressions(n=30)

    # Run Alpha158 baseline
    print("  Running Alpha158 baseline...")
    baseline = _run_backtest(config_path, "alpha158", [])
    base_sharpe = baseline.get("sharpe_ratio", -999.0)

    # Run combined mode
    print(f"  Running combined (Alpha158 + {len(exprs)} custom factors)...")
    combined = _run_backtest(config_path, "combined", exprs)
    comb_sharpe = combined.get("sharpe_ratio", -999.0)

    delta = comb_sharpe - base_sharpe
    print(f"  Baseline Sharpe={base_sharpe:+.3f}  Combined Sharpe={comb_sharpe:+.3f}  "
          f"Delta={delta:+.3f}")

    if delta > 0:
        print(f"  GATE PASS — combined beats baseline by {delta:+.3f}")
        # Update backtest metrics in library
        for eid in newly_added_ids:
            library.update_backtest(
                expression=library._data["factors"][eid]["expression"],
                sharpe=comb_sharpe,
                ann_ret=combined.get("annualized_return", 0.0),
                mdd=combined.get("max_drawdown", 0.0),
            )
        return True
    else:
        print(f"  GATE FAIL — combined does NOT beat baseline (delta={delta:+.3f})")
        print(f"  Rolling back {len(newly_added_ids)} factor(s) from library...")
        data = library._data
        for eid in newly_added_ids:
            data["factors"].pop(eid, None)
        data["metadata"]["total_factors"] = len(data["factors"])
        library._save()
        print(f"  Library rolled back to {library.total()} factors.")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-regime factor IC evaluation")
    parser.add_argument("--config",          required=True)
    parser.add_argument("--factors",         required=True, help="JSON array of expressions")
    parser.add_argument("--hypothesis",      default="")
    parser.add_argument("--phase",           default="original")
    parser.add_argument("--trajectory-id",   default="")
    parser.add_argument("--out-dir",         default="runs/current")
    parser.add_argument("--no-regime-filter", action="store_true",
                        help="Disable cross-regime filter (use full-period IC only)")
    parser.add_argument("--no-backtest-gate", action="store_true",
                        help="Disable backtest gate (skip combined vs baseline check)")
    args = parser.parse_args()

    cfg = RunConfig.from_json(args.config)
    try:
        expressions: list[str] = json.loads(args.factors)
    except json.JSONDecodeError as exc:
        print(f"ERROR: --factors must be a valid JSON array. Got: {args.factors!r}", file=sys.stderr)
        print(f"  {exc}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instruments = [to_qlib_sym(c) for c in cfg.universe_codes] if cfg.universe_codes else []
    if not instruments:
        print("ERROR: universe_codes empty — run pipeline.run() first", file=sys.stderr)
        sys.exit(1)

    regime_filter = not args.no_regime_filter
    print(f"\nEvaluating {len(expressions)} expression(s) "
          f"({'cross-regime' if regime_filter else 'full-period'} IC)...")
    print(f"Full period: {cfg.train_start} ~ {cfg.valid_end}")
    print(f"Bull periods: 2019-21, 2024  |  Bear periods: 2018, 2022, 2023\n")

    # ── Evaluate IC ──────────────────────────────────────────────────────────
    if regime_filter:
        results = evaluate_factors_cross_regime(
            expressions=expressions,
            instruments=instruments,
            label_expr=cfg.label_expr,
        )
    else:
        raw = evaluate_factors(
            expressions=expressions,
            instruments=instruments,
            train_start=cfg.train_start,
            valid_end=cfg.valid_end,
            label_expr=cfg.label_expr,
        )
        # Wrap in same format as cross-regime results
        results = [{**r, "cross_regime_stable": abs(r.get("rank_icir",0)) >= _FULL_THRESHOLD,
                    "regime_consistency": "", "bull_rank_icir": 0.0, "bear_rank_icir": 0.0}
                   for r in raw]

    # ── Print table ───────────────────────────────────────────────────────────
    hdr = f"{'Expression':<46} {'RICIR':>7} {'Bull':>7} {'Bear':>7} {'Days':>5}  Status"
    print(hdr)
    print("─" * len(hdr))

    accepted: list[dict] = []
    for r in results:
        expr_s = r.get("expression", "")[:44]
        ricir  = r.get("rank_icir", 0.0)
        bull   = r.get("bull_rank_icir", 0.0)
        bear   = r.get("bear_rank_icir", 0.0)
        days   = r.get("n_days", 0)
        stable = r.get("cross_regime_stable", False)
        cons   = r.get("regime_consistency", "")

        if r.get("error"):
            status = "ERROR"
        elif regime_filter:
            # Cross-regime: must pass full-period threshold AND regime stability
            if abs(ricir) >= _FULL_THRESHOLD and stable:
                status = f"ACCEPT({cons[:3].upper()})"
                accepted.append(r)
            elif abs(ricir) >= _FULL_THRESHOLD:
                status = "REGIME_FAIL"   # passes full but not regime-stable
            else:
                status = "REJECT"
        else:
            if abs(ricir) >= _FULL_THRESHOLD:
                status = "ACCEPT"
                accepted.append(r)
            else:
                status = "REJECT"

        print(f"{expr_s:<46} {ricir:>+7.3f} {bull:>+7.3f} {bear:>+7.3f} {days:>5}  {status}")

    print(f"\nAccepted: {len(accepted)}/{len(results)}"
          f" (|RankICIR|>={_FULL_THRESHOLD} + cross-regime stable)")

    # ── Write eval output ─────────────────────────────────────────────────────
    eval_output = {
        "config": args.config,
        "hypothesis": args.hypothesis,
        "phase": args.phase,
        "trajectory_id": args.trajectory_id,
        "regime_filter": regime_filter,
        "threshold": _FULL_THRESHOLD,
        "regime_threshold": _REGIME_THRESHOLD,
        "results": results,
        "accepted_count": len(accepted),
    }
    eval_path = out_dir / "factor_eval.json"
    eval_path.write_text(json.dumps(eval_output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results written to: {eval_path}")

    if not accepted:
        return

    # ── Add to library (provisional) ─────────────────────────────────────────
    library = FactorLibrary(_RUNS_DIR / "factor_library.json")
    newly_added: list[str] = []

    for r in accepted:
        import hashlib
        fid = hashlib.md5(r["expression"].strip().encode()).hexdigest()
        entry = make_entry(
            expression=r["expression"],
            hypothesis=args.hypothesis,
            phase=args.phase,
            metrics=r,
            trajectory_id=args.trajectory_id,
            notes=f"regime={r.get('regime_consistency','')} "
                  f"bull_ricir={r.get('bull_rank_icir',0):+.3f} "
                  f"bear_ricir={r.get('bear_rank_icir',0):+.3f}",
        )
        # Patch regime fields onto entry
        entry.bull_rank_ic   = r.get("bull_rank_ic",   0.0)
        entry.bull_rank_icir = r.get("bull_rank_icir",  0.0)
        entry.bear_rank_ic   = r.get("bear_rank_ic",   0.0)
        entry.bear_rank_icir = r.get("bear_rank_icir",  0.0)
        entry.cross_regime_stable = r.get("cross_regime_stable", False)
        entry.regime_consistency  = r.get("regime_consistency", "")

        if library.add(entry):
            newly_added.append(fid)
            print(f"  Provisional: {r['expression'][:55]}  "
                  f"(bull={r.get('bull_rank_icir',0):+.3f} "
                  f"bear={r.get('bear_rank_icir',0):+.3f})")

    if not newly_added:
        return

    print(f"\nLibrary now has {library.total()} factor(s) (provisional).")

    # ── Backtest gate ─────────────────────────────────────────────────────────
    if not args.no_backtest_gate and library.total() >= _BACKTEST_TRIGGER:
        passed = _backtest_gate(args.config, library, newly_added)
        if passed:
            print(f"  Library confirmed: {library.total()} factors.")
        # If failed, factors already rolled back inside _backtest_gate
    else:
        if library.total() < _BACKTEST_TRIGGER:
            print(f"  (Backtest gate pending: need {_BACKTEST_TRIGGER} factors, have {library.total()})")

    # ── Summary ───────────────────────────────────────────────────────────────
    best = library.get_best(n=5, metric="rank_icir")
    if best:
        print(f"\nTop library factors (|RankICIR|):")
        for i, e in enumerate(best, 1):
            regime_info = (f" [{e.regime_consistency}  "
                           f"bull={e.bull_rank_icir:+.3f} bear={e.bear_rank_icir:+.3f}]"
                           if e.bull_rank_icir != 0 else "")
            print(f"  {i}. {e.rank_icir:+.3f}{regime_info}  {e.expression[:50]}")


if __name__ == "__main__":
    main()
