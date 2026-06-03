"""Factor library: persistent JSON store for discovered Qlib factor expressions.

Mirrors QuantAlpha's all_factors_library.json structure.
Stored at runs/factor_library.json (version-controlled via evolution_log.md).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).parent.parent.parent.parent
_DEFAULT_LIBRARY_PATH = _REPO_ROOT / "runs" / "factor_library.json"


@dataclass
class FactorEntry:
    factor_id:   str          # MD5 of expression
    expression:  str          # Qlib DSL string
    hypothesis:  str          # Market hypothesis that generated this factor
    phase:       str          # original | mutation | crossover
    trajectory_id: str = ""   # Links back to the evolution trajectory

    # IC metrics (full train+valid period)
    ic:          float = 0.0
    icir:        float = 0.0
    rank_ic:     float = 0.0
    rank_icir:   float = 0.0
    n_days:      int   = 0

    # Cross-regime IC (Direction 1: regime-robust factor selection)
    bull_rank_ic:    float = 0.0   # IC in bull market periods (2019-21, 2024)
    bull_rank_icir:  float = 0.0
    bear_rank_ic:    float = 0.0   # IC in bear market periods (2018, 2022, 2023)
    bear_rank_icir:  float = 0.0
    cross_regime_stable: bool = False   # True if |RankICIR| >= 0.05 in both regimes
    regime_consistency:  str  = ""      # "contrarian" | "momentum" | "unstable"

    # Full backtest metrics (filled when periodic backtest runs)
    backtest_sharpe:   float | None = None
    backtest_ann_ret:  float | None = None
    backtest_mdd:      float | None = None

    created_at:  str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes:       str = ""


class FactorLibrary:
    """Persistent JSON-backed store of QuantAlpha-style discovered factors."""

    def __init__(self, path: Path = _DEFAULT_LIBRARY_PATH) -> None:
        self.path = path
        self._data: dict[str, Any] = self._load()

    # ── CRUD ─────────────────────────────────────────────────────────────────

    def add(self, entry: FactorEntry) -> bool:
        """Add a factor. Returns False if duplicate (same expression already present)."""
        if self.find_by_expression(entry.expression) is not None:
            logger.debug("Duplicate factor skipped: %s", entry.expression[:60])
            return False
        self._data["factors"][entry.factor_id] = asdict(entry)
        self._data["metadata"]["total_factors"] = len(self._data["factors"])
        self._data["metadata"]["last_updated"] = datetime.now(timezone.utc).isoformat()
        self._save()
        return True

    def find_by_expression(self, expression: str) -> FactorEntry | None:
        """Find an existing entry with the same expression string."""
        fid = _factor_id(expression)
        raw = self._data["factors"].get(fid)
        if raw:
            return FactorEntry(**raw)
        return None

    def export_expressions(
        self, n: int = 20, metric: str = "rank_icir"
    ) -> list[str]:
        """Return top-N factor expressions for use in pipeline config.

        Usage:
            exprs = library.export_expressions(n=10)
            config.factor_source = "custom"       # or "combined"
            config.custom_factor_exprs = exprs
            metrics = pipeline.run(config)
        """
        return [e.expression for e in self.get_best(n, metric)]

    def get_best(self, n: int = 10, metric: str = "rank_icir") -> list[FactorEntry]:
        """Return top-N factors sorted by metric (descending absolute value)."""
        entries = [FactorEntry(**v) for v in self._data["factors"].values()]
        return sorted(entries, key=lambda e: abs(getattr(e, metric, 0.0)), reverse=True)[:n]

    def all(self) -> list[FactorEntry]:
        return [FactorEntry(**v) for v in self._data["factors"].values()]

    def total(self) -> int:
        return len(self._data["factors"])

    def update_backtest(
        self, expression: str,
        sharpe: float, ann_ret: float, mdd: float,
    ) -> None:
        fid = _factor_id(expression)
        if fid in self._data["factors"]:
            self._data["factors"][fid]["backtest_sharpe"]  = sharpe
            self._data["factors"][fid]["backtest_ann_ret"] = ann_ret
            self._data["factors"][fid]["backtest_mdd"]     = mdd
            self._save()

    # ── I/O ──────────────────────────────────────────────────────────────────

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception as exc:
                # MI-2: warn loudly — silent reset would lose all discovered factors
                logger.warning(
                    "factor_library.json at %s is corrupted (%s) — starting empty. "
                    "Back up or inspect the file before continuing.", self.path, exc
                )
        return {
            "metadata": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "last_updated": datetime.now(timezone.utc).isoformat(),
                "total_factors": 0,
                "version": "1.0",
            },
            "factors": {},
        }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _factor_id(expression: str) -> str:
    """Stable MD5 hash of an expression string."""
    return hashlib.md5(expression.strip().encode()).hexdigest()


def make_entry(
    expression: str,
    hypothesis: str,
    phase: str,
    metrics: dict[str, Any],
    trajectory_id: str = "",
    notes: str = "",
) -> FactorEntry:
    """Convenience constructor used by the skill and eval_factors.py."""
    return FactorEntry(
        factor_id=_factor_id(expression),
        expression=expression,
        hypothesis=hypothesis,
        phase=phase,
        trajectory_id=trajectory_id,
        ic=metrics.get("ic", 0.0),
        icir=metrics.get("icir", 0.0),
        rank_ic=metrics.get("rank_ic", 0.0),
        rank_icir=metrics.get("rank_icir", 0.0),
        n_days=metrics.get("n_days", 0),
        notes=notes,
    )
