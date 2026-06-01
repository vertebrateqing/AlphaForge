"""Trajectory data structures for the evolutionary factor discovery system.

A Trajectory captures the full lifecycle of one factor discovery attempt:
  hypothesis → factor code → backtest IC → feedback → next generation

Design inspired by trajectory-based self-evolution: each attempt records
what was tried, how it performed, and why, so the LLM can reason about
history when generating the next mutation or crossover.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class RoundPhase(str, Enum):
    ORIGINAL  = "original"
    MUTATION  = "mutation"
    CROSSOVER = "crossover"


@dataclass
class FactorSpec:
    """One factor produced by the LLM."""
    name: str
    description: str
    hypothesis: str        # why this factor should predict returns
    code: str              # Python function body: (bars: pd.DataFrame) -> pd.Series
    expression: str = ""   # compact math expression, e.g. "close/MA(close,20) - 1"
    variables: dict[str, str] = field(default_factory=dict)  # param -> description

    def to_dict(self) -> dict[str, Any]:
        return {
            "name":        self.name,
            "description": self.description,
            "hypothesis":  self.hypothesis,
            "code":        self.code,
            "expression":  self.expression,
            "variables":   self.variables,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FactorSpec":
        return cls(
            name        = d.get("name", ""),
            description = d.get("description", ""),
            hypothesis  = d.get("hypothesis", ""),
            code        = d.get("code", ""),
            expression  = d.get("expression", ""),
            variables   = d.get("variables", {}),
        )


@dataclass
class BacktestMetrics:
    """Metrics from evaluating a factor on historical data."""
    ic:               float = 0.0
    rank_ic:          float = 0.0
    ic_ir:            float = 0.0   # IC / std(IC)
    rank_ic_ir:       float = 0.0
    ic_win_rate:      float = 0.0   # fraction of dates with IC > 0
    annualized_return: float = 0.0
    max_drawdown:     float = 0.0
    sharpe:           float = 0.0
    n_dates:          int   = 0     # number of evaluation dates

    @property
    def primary(self) -> float:
        """RankIC is the primary ranking metric, same as QuantaAlpha."""
        return self.rank_ic

    def is_valid(self) -> bool:
        return self.n_dates >= 10

    def to_dict(self) -> dict[str, Any]:
        return {
            "ic":               self.ic,
            "rank_ic":          self.rank_ic,
            "ic_ir":            self.ic_ir,
            "rank_ic_ir":       self.rank_ic_ir,
            "ic_win_rate":      self.ic_win_rate,
            "annualized_return": self.annualized_return,
            "max_drawdown":     self.max_drawdown,
            "sharpe":           self.sharpe,
            "n_dates":          self.n_dates,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BacktestMetrics":
        return cls(**{k: d.get(k, 0.0) for k in (
            "ic", "rank_ic", "ic_ir", "rank_ic_ir", "ic_win_rate",
            "annualized_return", "max_drawdown", "sharpe",
        )}, n_dates=int(d.get("n_dates", 0)))


@dataclass
class StrategyTrajectory:
    """Complete record of one evolutionary attempt.

    Tracks the full lineage so the LLM sees what has been tried
    and how it performed before generating the next hypothesis.
    """
    trajectory_id: str
    direction_id:  str        # which research direction (0, 1, 2, ...)
    round_idx:     int
    phase:         RoundPhase

    # ── Hypothesis ──────────────────────────────────────────────
    hypothesis:     str = ""  # concise research hypothesis
    reasoning:      str = ""  # detailed justification
    observation:    str = ""  # empirical observation this builds on

    # ── Factors ─────────────────────────────────────────────────
    factors: list[FactorSpec] = field(default_factory=list)

    # ── Evaluation ──────────────────────────────────────────────
    metrics:  BacktestMetrics = field(default_factory=BacktestMetrics)
    feedback: str = ""        # LLM-generated feedback on results

    # ── Lineage ─────────────────────────────────────────────────
    parent_ids: list[str] = field(default_factory=list)

    # ── Meta ────────────────────────────────────────────────────
    created_at: float = field(default_factory=time.time)
    extra:      dict[str, Any] = field(default_factory=dict)

    @classmethod
    def make_id(cls, direction_id: str, round_idx: int,
                phase: RoundPhase, ts: float | None = None) -> str:
        ts = ts or time.time()
        raw = f"{direction_id}:{round_idx}:{phase.value}:{ts}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]  # noqa: S324

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "direction_id":  self.direction_id,
            "round_idx":     self.round_idx,
            "phase":         self.phase.value,
            "hypothesis":    self.hypothesis,
            "reasoning":     self.reasoning,
            "observation":   self.observation,
            "factors":       [f.to_dict() for f in self.factors],
            "metrics":       self.metrics.to_dict(),
            "feedback":      self.feedback,
            "parent_ids":    self.parent_ids,
            "created_at":    self.created_at,
            "extra":         self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrategyTrajectory":
        return cls(
            trajectory_id = d["trajectory_id"],
            direction_id  = d["direction_id"],
            round_idx     = d["round_idx"],
            phase         = RoundPhase(d["phase"]),
            hypothesis    = d.get("hypothesis", ""),
            reasoning     = d.get("reasoning", ""),
            observation   = d.get("observation", ""),
            factors       = [FactorSpec.from_dict(f) for f in d.get("factors", [])],
            metrics       = BacktestMetrics.from_dict(d.get("metrics", {})),
            feedback      = d.get("feedback", ""),
            parent_ids    = d.get("parent_ids", []),
            created_at    = d.get("created_at", time.time()),
            extra         = d.get("extra", {}),
        )

    def summary(self, max_factors: int = 3) -> str:
        """Compact text summary for feeding to LLM context."""
        factor_lines = "\n".join(
            f"  - {f.name}: {f.expression or f.description}"
            for f in self.factors[:max_factors]
        )
        m = self.metrics
        return (
            f"[{self.phase.value.upper()} round={self.round_idx} "
            f"dir={self.direction_id} id={self.trajectory_id}]\n"
            f"Hypothesis: {self.hypothesis}\n"
            f"Factors ({len(self.factors)}):\n{factor_lines}\n"
            f"Metrics: IC={m.ic:.4f} RankIC={m.rank_ic:.4f} "
            f"ICIR={m.ic_ir:.3f} ann_ret={m.annualized_return:.1%}\n"
            f"Feedback: {self.feedback[:200] if self.feedback else '(none)'}"
        )


class TrajectoryPool:
    """Stores and manages all trajectories across directions and rounds.

    Supports persistence to JSON so evolution can resume after interruption.
    """

    def __init__(self, save_path: Path | None = None) -> None:
        self._save_path = save_path
        # direction_id -> phase -> list[StrategyTrajectory]
        self._pool: dict[str, dict[str, list[StrategyTrajectory]]] = {}
        if save_path and save_path.exists():
            self.load(save_path)

    # ── Storage ─────────────────────────────────────────────────────────

    def add(self, traj: StrategyTrajectory) -> None:
        d = self._pool.setdefault(traj.direction_id, {})
        d.setdefault(traj.phase.value, []).append(traj)
        if self._save_path:
            self.save(self._save_path)

    def get(self, trajectory_id: str) -> StrategyTrajectory | None:
        for d in self._pool.values():
            for phase_list in d.values():
                for t in phase_list:
                    if t.trajectory_id == trajectory_id:
                        return t
        return None

    def all_trajectories(self) -> list[StrategyTrajectory]:
        result = []
        for d in self._pool.values():
            for phase_list in d.values():
                result.extend(phase_list)
        return result

    def by_direction(self, direction_id: str) -> list[StrategyTrajectory]:
        d = self._pool.get(direction_id, {})
        result = []
        for phase_list in d.values():
            result.extend(phase_list)
        return result

    def by_phase(self, phase: RoundPhase) -> list[StrategyTrajectory]:
        result = []
        for d in self._pool.values():
            result.extend(d.get(phase.value, []))
        return result

    def latest_by_direction(self, direction_id: str,
                            phase: RoundPhase | None = None) -> StrategyTrajectory | None:
        """Return the most recent trajectory for a direction (optionally filtered by phase)."""
        candidates = self.by_direction(direction_id)
        if phase:
            candidates = [t for t in candidates if t.phase == phase]
        if not candidates:
            return None
        return max(candidates, key=lambda t: t.created_at)

    def best_by_metric(self, n: int = 5) -> list[StrategyTrajectory]:
        """Return top-N trajectories ranked by RankIC."""
        all_t = [t for t in self.all_trajectories() if t.metrics.is_valid()]
        all_t.sort(key=lambda t: t.metrics.primary, reverse=True)
        return all_t[:n]

    # ── Parent selection ─────────────────────────────────────────────────

    def select_mutation_parent(self, direction_id: str) -> StrategyTrajectory | None:
        """Mutation parent = latest trajectory from the same direction."""
        return self.latest_by_direction(direction_id)

    def select_crossover_parents(
        self,
        n_parents: int = 2,
        strategy: str = "best",
        from_rounds: list[int] | None = None,
    ) -> list[StrategyTrajectory]:
        """Select parents for crossover.

        strategy:
          "best"     - highest RankIC candidates
          "diverse"  - one from each direction
          "random"   - uniformly random
        """
        candidates = [t for t in self.all_trajectories() if t.metrics.is_valid()]
        if from_rounds:
            candidates = [t for t in candidates if t.round_idx in from_rounds]
        if not candidates:
            candidates = self.all_trajectories()
        if not candidates:
            return []

        if strategy == "best":
            candidates.sort(key=lambda t: t.metrics.primary, reverse=True)
            return candidates[:n_parents]

        if strategy == "diverse":
            by_dir: dict[str, StrategyTrajectory] = {}
            for t in sorted(candidates, key=lambda t: t.metrics.primary, reverse=True):
                if t.direction_id not in by_dir:
                    by_dir[t.direction_id] = t
            pool = list(by_dir.values())
            return pool[:n_parents] if len(pool) >= n_parents else candidates[:n_parents]

        # random
        return random.sample(candidates, min(n_parents, len(candidates)))

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "trajectories": [t.to_dict() for t in self.all_trajectories()]
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text())
            for td in data.get("trajectories", []):
                t = StrategyTrajectory.from_dict(td)
                d = self._pool.setdefault(t.direction_id, {})
                d.setdefault(t.phase.value, []).append(t)
            logger.info("Loaded %d trajectories from %s",
                        len(self.all_trajectories()), path)
        except Exception as exc:
            logger.error("Failed to load trajectory pool: %s", exc)

    # ── Stats ────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        all_t = self.all_trajectories()
        valid = [t for t in all_t if t.metrics.is_valid()]
        return {
            "total":        len(all_t),
            "valid":        len(valid),
            "directions":   len(self._pool),
            "best_rank_ic": max((t.metrics.rank_ic for t in valid), default=0.0),
            "phases": {
                p.value: len(self.by_phase(p)) for p in RoundPhase
            },
        }
