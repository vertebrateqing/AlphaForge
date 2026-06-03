#!/usr/bin/env python3
"""Walk-forward monthly retraining pipeline.

Usage:
    # Walk-forward mode (monthly retraining):
    python scripts/run_walk_forward.py --config runs/current/config.json --walk-forward

    # Standard mode (single train + predict, same as scripts/run.py):
    python scripts/run_walk_forward.py --config runs/current/config.json

When --walk-forward is given (or config.walk_forward = True), the pipeline
retrains a fresh LGBModel each month using only data strictly before that
month, then concatenates predictions and runs a single qlib_backtest.

Without --walk-forward (and config.walk_forward = False), falls back to the
standard pipeline.run() which trains once on the full train/valid window.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure backend/ is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.quant_research.config import RunConfig
from app.quant_research.pipeline import run
from app.quant_research.walk_forward import run_walk_forward


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AlphaForge walk-forward (or standard) pipeline runner"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to RunConfig JSON file (e.g. runs/current/config.json)",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        default=False,
        help=(
            "Enable walk-forward monthly retraining.  "
            "Overrides config.walk_forward if set."
        ),
    )
    args = parser.parse_args()

    cfg = RunConfig.from_json(args.config)

    # CLI flag takes precedence over the config field
    use_walk_forward: bool = args.walk_forward or cfg.walk_forward

    if use_walk_forward:
        # Stamp the flag into the config so the run artefact reflects what was used
        cfg.walk_forward = True
        metrics = run_walk_forward(cfg)
    else:
        metrics = run(cfg)

    # Write back updated config (e.g. universe_codes populated during run)
    cfg.to_json(args.config)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
