#!/usr/bin/env python3
"""AlphaForge quant_research pipeline entry point.

Usage:
    python scripts/run.py --config runs/current/config.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

# ensure backend is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.quant_research import run
from app.quant_research.config import RunConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AlphaForge quant research pipeline")
    parser.add_argument("--config", required=True, help="Path to RunConfig JSON file")
    args = parser.parse_args()

    cfg = RunConfig.from_json(args.config)
    metrics = run(cfg)
    # CB-1 fix: write updated config (with universe_codes populated) back to the
    # input file so subsequent eval_factors.py calls can find the instrument list.
    cfg.to_json(args.config)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
