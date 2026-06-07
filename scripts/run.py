#!/usr/bin/env python3
"""AlphaForge pipeline entry point.

Usage:
    python scripts/run.py --config runs/current/config.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.quant_research.config import RunConfig
from app.quant_research.walk_forward import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AlphaForge pipeline")
    parser.add_argument("--config", required=True, help="Path to RunConfig JSON")
    args = parser.parse_args()

    cfg = RunConfig.from_json(args.config)
    metrics = run(cfg)
    cfg.to_json(args.config)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
