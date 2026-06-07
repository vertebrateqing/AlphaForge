"""CLI tool to pre-fetch and cache fundamental data for AlphaForge.

Usage
-----
    python scripts/fetch_fundamental.py \\
        --config runs/current/config.json \\
        --features EP BP ROE_trend

Options
-------
--config    Path to a RunConfig JSON file (provides universe + date range).
--features  Space-separated list of features to prefetch.
            Choices: EP, BP, DP, ROE_trend, OCF_quality
--codes     Override codes (space-separated 6-digit codes).  If omitted,
            uses the universe from the config file.
--start     Override start date (YYYY-MM-DD).
--end       Override end date (YYYY-MM-DD).
--cache-dir Override cache directory (default: ~/.cache/alphaforge/fundamental).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure backend package is importable when run from repo root
_REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO_ROOT / "backend"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _log(msg: str) -> None:
    from datetime import datetime
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-fetch and cache fundamental data for AlphaForge."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to RunConfig JSON (provides universe + date range).",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        required=True,
        choices=["EP", "BP", "DP", "ROE_trend", "OCF_quality"],
        help="Features to prefetch.",
    )
    parser.add_argument(
        "--codes",
        nargs="+",
        default=None,
        help="Override stock codes (6-digit, space-separated).",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Override start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Override end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="~/.cache/alphaforge/fundamental",
        help="Cache directory (default: ~/.cache/alphaforge/fundamental).",
    )
    args = parser.parse_args()

    # ── Resolve config ────────────────────────────────────────────────────
    from app.quant_research.config import RunConfig
    from app.quant_research.pipeline import _resolve_universe
    from app.quant_research.fundamental_data import FundamentalDataLoader

    config: RunConfig | None = None
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            _log(f"ERROR: config file not found: {config_path}")
            return 1
        config = RunConfig.from_json(str(config_path))
        _log(f"Loaded config: {config_path}")

    # ── Resolve codes ─────────────────────────────────────────────────────
    if args.codes:
        codes = [c.zfill(6) for c in args.codes]
        _log(f"Using {len(codes)} codes from --codes argument")
    elif config is not None:
        codes = _resolve_universe(config)
        _log(f"Using {len(codes)} codes from config universe: {config.universe}")
    else:
        _log("ERROR: must provide --config or --codes")
        return 1

    # ── Resolve date range ────────────────────────────────────────────────
    if args.start:
        start = args.start
    elif config is not None:
        start = config.train_start
    else:
        start = "2018-01-01"

    if args.end:
        end = args.end
    elif config is not None:
        end = config.test_end
    else:
        from datetime import date
        end = date.today().isoformat()

    _log(f"Date range: {start} ~ {end}")
    _log(f"Features: {args.features}")
    _log(f"Cache dir: {args.cache_dir}")
    _log(f"Total codes: {len(codes)}")
    print()

    # ── Prefetch ──────────────────────────────────────────────────────────
    loader = FundamentalDataLoader(cache_dir=args.cache_dir)

    t_start = time.time()
    success_total: list[str] = []
    failed_total:  list[str] = []

    for i, code in enumerate(codes, start=1):
        code_ok = True
        for feat in args.features:
            try:
                series = loader._load_one(code, feat, start, end)
                if series is None or series.empty:
                    _log(f"  [{i:3d}/{len(codes)}] {code}  {feat}: no data")
                    code_ok = False
                else:
                    _log(f"  [{i:3d}/{len(codes)}] {code}  {feat}: "
                         f"{len(series)} rows  "
                         f"{series.index.min().date()} ~ {series.index.max().date()}")
            except Exception as exc:
                _log(f"  [{i:3d}/{len(codes)}] {code}  {feat}: ERROR — {exc}")
                code_ok = False

        if code_ok:
            success_total.append(code)
        else:
            failed_total.append(code)

    elapsed = time.time() - t_start
    print()
    _log("=" * 60)
    _log(f"Prefetch complete  elapsed={elapsed:.1f}s")
    _log(f"  Success : {len(success_total)} codes")
    _log(f"  Failed  : {len(failed_total)} codes")
    if failed_total:
        _log(f"  Failed codes: {failed_total[:20]}"
             + ("..." if len(failed_total) > 20 else ""))

    return 0 if not failed_total else 2


if __name__ == "__main__":
    sys.exit(main())
