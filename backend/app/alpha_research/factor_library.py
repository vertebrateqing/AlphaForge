"""FactorLibrary: persistent JSON-backed registry of generated factors.

Survives process restarts. Acts as the single source of truth for factor
metadata, performance history, and lineage.

Deduplication key: MD5(name + expression) — same formula always maps to the
same factor_id regardless of which trajectory generated it.
"""

from __future__ import annotations

import json
import logging
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.research.factor_store import FactorStore

logger = logging.getLogger(__name__)

_LIBRARY_VERSION = 1


@dataclass
class FactorRecord:
    """Complete metadata record for one factor in the library."""
    factor_id:        str
    name:             str
    expression:       str
    code:             str
    description:      str
    hypothesis:       str
    category:         str              # "llm_generated" | "builtin" | "evolved"

    # Lineage
    trajectory_id:    str | None
    parent_ids:       list[str]
    evolution_phase:  str              # "original" | "mutation" | "crossover"
    round_idx:        int

    # Performance
    rank_ic:          float
    ic_ir:            float
    backtest_sharpe:  float
    backtest_mdd:     float
    n_eval_dates:     int

    # Quality
    quality_passed:   bool
    quality_severity: str

    # Meta
    created_at:       str             # ISO8601
    updated_at:       str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FactorRecord":
        return cls(
            factor_id       = d["factor_id"],
            name            = d["name"],
            expression      = d["expression"],
            code            = d.get("code", ""),
            description     = d.get("description", ""),
            hypothesis      = d.get("hypothesis", ""),
            category        = d.get("category", "llm_generated"),
            trajectory_id   = d.get("trajectory_id"),
            parent_ids      = d.get("parent_ids", []),
            evolution_phase = d.get("evolution_phase", "original"),
            round_idx       = int(d.get("round_idx", 0)),
            rank_ic         = float(d.get("rank_ic", 0.0)),
            ic_ir           = float(d.get("ic_ir", 0.0)),
            backtest_sharpe = float(d.get("backtest_sharpe", 0.0)),
            backtest_mdd    = float(d.get("backtest_mdd", 0.0)),
            n_eval_dates    = int(d.get("n_eval_dates", 0)),
            quality_passed  = bool(d.get("quality_passed", True)),
            quality_severity= d.get("quality_severity", "none"),
            created_at      = d.get("created_at", ""),
            updated_at      = d.get("updated_at", ""),
        )


class FactorLibrary:
    """Persistent, JSON-backed registry of all evaluated factors.

    Deduplication: factors with the same (name, expression) share a factor_id
    (MD5 hash). Adding a record with an existing factor_id performs an upsert.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._factors: dict[str, FactorRecord] = {}  # factor_id -> record
        if path.exists():
            self.load()

    # ── Core operations ───────────────────────────────────────────────────

    def add(self, record: FactorRecord) -> str:
        """Upsert record by factor_id. Returns factor_id.

        If a record with the same factor_id exists, it is replaced (upsert).
        """
        self._factors[record.factor_id] = record
        self.save()
        return record.factor_id

    def get(self, factor_id: str) -> FactorRecord | None:
        return self._factors.get(factor_id)

    def list(
        self,
        category: str | None = None,
        min_rank_ic: float = 0.0,
        max_rank_ic: float = 1.0,
        sort_by: str = "rank_ic",
        limit: int = 100,
    ) -> list[FactorRecord]:
        """Return filtered and sorted list of factor records."""
        records = list(self._factors.values())

        # Filter
        if category is not None:
            records = [r for r in records if r.category == category]
        records = [r for r in records if min_rank_ic <= r.rank_ic <= max_rank_ic]

        # Sort
        if sort_by == "rank_ic":
            records.sort(key=lambda r: r.rank_ic, reverse=True)
        elif sort_by == "ic_ir":
            records.sort(key=lambda r: r.ic_ir, reverse=True)
        elif sort_by == "backtest_sharpe":
            records.sort(key=lambda r: r.backtest_sharpe, reverse=True)
        elif sort_by == "created_at":
            records.sort(key=lambda r: r.created_at, reverse=True)

        return records[:limit]

    def top_n(self, n: int = 20, metric: str = "rank_ic") -> list[FactorRecord]:
        """Return top N factors by the given metric."""
        return self.list(sort_by=metric, limit=n)

    def update_backtest_metrics(
        self,
        factor_id: str,
        sharpe: float,
        mdd: float,
    ) -> None:
        """Update backtest performance metrics for an existing factor."""
        record = self._factors.get(factor_id)
        if record is None:
            logger.warning("update_backtest_metrics: factor_id '%s' not found", factor_id)
            return
        from datetime import datetime
        record.backtest_sharpe = sharpe
        record.backtest_mdd = mdd
        record.updated_at = datetime.utcnow().isoformat()
        self.save()

    def to_factor_store(
        self,
        factor_store: FactorStore,
        min_rank_ic: float = 0.02,
    ) -> int:
        """Register all passing factors into FactorStore.

        Only registers factors with rank_ic >= min_rank_ic and quality_passed=True.
        Returns the count of newly registered factors.
        """
        count = 0
        for record in self._factors.values():
            if record.rank_ic < min_rank_ic:
                continue
            if not record.quality_passed:
                continue
            try:
                compute_fn = _make_compute_fn(record.code)
            except Exception as exc:
                logger.warning(
                    "Could not create compute function for factor '%s': %s",
                    record.name, exc,
                )
                continue

            factor_store.register(
                name       = record.name,
                category   = record.category,
                compute_fn = compute_fn,
                description= record.description,
            )
            count += 1
            logger.debug("Registered factor '%s' from library", record.name)

        logger.info("to_factor_store: registered %d factors (min_rank_ic=%.3f)", count, min_rank_ic)
        return count

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self) -> None:
        """Write library to JSON file. Parent directories are created if needed."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": _LIBRARY_VERSION,
            "factors": {
                fid: rec.to_dict()
                for fid, rec in self._factors.items()
            },
        }
        try:
            self._path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        except Exception as exc:
            logger.error("FactorLibrary.save() failed: %s", exc)

    def load(self) -> None:
        """Read library from JSON file."""
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text())
            factors_raw = data.get("factors", {})
            self._factors = {
                fid: FactorRecord.from_dict(rec_dict)
                for fid, rec_dict in factors_raw.items()
            }
            logger.info(
                "FactorLibrary loaded %d factors from %s",
                len(self._factors), self._path,
            )
        except Exception as exc:
            logger.error("FactorLibrary.load() failed: %s", exc)
            self._factors = {}

    def __len__(self) -> int:
        return len(self._factors)


# ── Helper ────────────────────────────────────────────────────────────────────

def _make_compute_fn(code: str):  # type: ignore[return]
    """Create a compute callable from factor code string."""
    namespace: dict[str, Any] = {}
    import numpy as np
    import pandas as pd
    namespace["pd"] = pd
    namespace["np"] = np
    exec(textwrap.dedent(code), namespace)  # noqa: S102
    compute_fn = namespace.get("compute")
    if compute_fn is None:
        raise ValueError("No 'compute' function found in factor code")
    return compute_fn
