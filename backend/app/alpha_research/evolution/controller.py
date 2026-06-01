"""Evolution controller: orchestrates the full Original→Mutation→Crossover loop.

Phase sequence (per QuantaAlpha architecture):
  Round 0: Original — one trajectory per direction (initial exploration)
  Round 1: Mutation  — orthogonal variants of each original
  Round 2: Crossover — hybrids across directions
  Round 3+: Mutation → Crossover repeating until max_rounds

The controller is stateful and supports resuming interrupted runs.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.alpha_research.trajectory import RoundPhase, StrategyTrajectory, TrajectoryPool

logger = logging.getLogger(__name__)


@dataclass
class EvolutionConfig:
    num_directions:      int   = 3       # parallel research directions
    max_rounds:          int   = 5       # total rounds (Original counts as round 0)
    enable_mutation:     bool  = True
    enable_crossover:    bool  = True
    crossover_n_parents: int   = 2       # parents per crossover
    crossover_strategy:  str   = "diverse"  # "best" | "diverse" | "random"
    n_factors_per_traj:  int   = 2       # factors to generate per trajectory
    forward_days:        int   = 5       # prediction horizon for IC evaluation
    save_dir:            str   = "/tmp/alphaforge_evolution"


@dataclass
class EvolutionTask:
    """Describes one unit of work for the runner."""
    task_id:     str
    phase:       RoundPhase
    direction_id: str
    round_idx:   int
    parent_ids:  list[str]          = field(default_factory=list)
    guidance:    dict[str, Any]     = field(default_factory=dict)
    # guidance contains: hypothesis, reasoning, observation (from mutation/crossover LLM)
    # and history: list of prior trajectory dicts for HypothesisGenerator


class EvolutionController:
    """Orchestrates trajectory generation across phases and rounds."""

    def __init__(
        self,
        config: EvolutionConfig,
        pool: TrajectoryPool | None = None,
    ) -> None:
        self.config = config
        save_path = Path(config.save_dir) / "trajectory_pool.json"
        self.pool  = pool or TrajectoryPool(save_path=save_path)
        self._state_path = Path(config.save_dir) / "controller_state.json"
        self._state_path.parent.mkdir(parents=True, exist_ok=True)

        # Runtime state
        self._current_round: int = 0
        self._current_phase: RoundPhase = RoundPhase.ORIGINAL
        self._completed_directions: set[str] = set()  # for original phase
        self._load_state()

    # ── Public API ───────────────────────────────────────────────────────

    def get_next_task(self) -> EvolutionTask | None:
        """Return the next task to execute, or None if evolution is complete."""
        if self._is_complete():
            return None

        if self._current_phase == RoundPhase.ORIGINAL:
            return self._next_original_task()

        if self._current_phase == RoundPhase.MUTATION:
            return self._next_mutation_task()

        if self._current_phase == RoundPhase.CROSSOVER:
            return self._next_crossover_task()

        return None

    def report_complete(self, trajectory: StrategyTrajectory) -> None:
        """Record a completed trajectory and advance state if needed."""
        self.pool.add(trajectory)

        if self._current_phase == RoundPhase.ORIGINAL:
            self._completed_directions.add(trajectory.direction_id)
            if len(self._completed_directions) >= self.config.num_directions:
                self._advance_phase()

        elif self._current_phase == RoundPhase.MUTATION:
            done = self.pool.by_phase(RoundPhase.MUTATION)
            # All directions have a mutation trajectory in current round
            dirs_with_mutation = {
                t.direction_id for t in done if t.round_idx == self._current_round
            }
            if len(dirs_with_mutation) >= self.config.num_directions:
                self._advance_phase()

        elif self._current_phase == RoundPhase.CROSSOVER:
            self._advance_phase()  # one crossover per round is enough

        self._save_state()

    def is_complete(self) -> bool:
        return self._is_complete()

    def best_trajectory(self) -> StrategyTrajectory | None:
        best = self.pool.best_by_metric(n=1)
        return best[0] if best else None

    def summary(self) -> dict[str, Any]:
        stats = self.pool.stats()
        return {
            "current_round": self._current_round,
            "current_phase": self._current_phase.value,
            "is_complete":   self._is_complete(),
            "pool":          stats,
            "best_rank_ic":  stats["best_rank_ic"],
        }

    # ── Task generation ──────────────────────────────────────────────────

    def _next_original_task(self) -> EvolutionTask | None:
        for i in range(self.config.num_directions):
            dir_id = str(i)
            if dir_id not in self._completed_directions:
                history = [
                    {
                        "hypothesis":   t.hypothesis,
                        "factor_names": [f.name for f in t.factors],
                        "rank_ic":      t.metrics.rank_ic,
                        "ic_ir":        t.metrics.ic_ir,
                        "feedback":     t.feedback,
                        "phase":        t.phase.value,
                        "round_idx":    t.round_idx,
                    }
                    for t in self.pool.by_direction(dir_id)
                ]
                return EvolutionTask(
                    task_id      = str(uuid.uuid4())[:8],
                    phase        = RoundPhase.ORIGINAL,
                    direction_id = dir_id,
                    round_idx    = 0,
                    guidance     = {"history": history},
                )
        return None

    def _next_mutation_task(self) -> EvolutionTask | None:
        # Find a direction that doesn't yet have a mutation in current round
        existing_dirs = {
            t.direction_id
            for t in self.pool.by_phase(RoundPhase.MUTATION)
            if t.round_idx == self._current_round
        }
        for i in range(self.config.num_directions):
            dir_id = str(i)
            if dir_id in existing_dirs:
                continue
            parent = self.pool.select_mutation_parent(dir_id)
            if parent is None:
                continue
            history = [
                {
                    "hypothesis":   t.hypothesis,
                    "factor_names": [f.name for f in t.factors],
                    "rank_ic":      t.metrics.rank_ic,
                    "ic_ir":        t.metrics.ic_ir,
                    "feedback":     t.feedback,
                    "phase":        t.phase.value,
                    "round_idx":    t.round_idx,
                }
                for t in self.pool.by_direction(dir_id)
            ]
            return EvolutionTask(
                task_id      = str(uuid.uuid4())[:8],
                phase        = RoundPhase.MUTATION,
                direction_id = dir_id,
                round_idx    = self._current_round,
                parent_ids   = [parent.trajectory_id],
                guidance     = {"history": history},
            )
        return None

    def _next_crossover_task(self) -> EvolutionTask | None:
        # Check if crossover already done this round
        existing = [
            t for t in self.pool.by_phase(RoundPhase.CROSSOVER)
            if t.round_idx == self._current_round
        ]
        if existing:
            return None  # already done

        # Select parents from the two most recent rounds
        recent_rounds = sorted({
            t.round_idx for t in self.pool.all_trajectories()
        }, reverse=True)[:2]

        parents = self.pool.select_crossover_parents(
            n_parents=self.config.crossover_n_parents,
            strategy=self.config.crossover_strategy,
            from_rounds=recent_rounds if recent_rounds else None,
        )
        if len(parents) < 2:
            # Not enough valid trajectories for crossover; skip
            self._advance_phase()
            return self.get_next_task()

        # Use direction 0 as "home" for the crossover trajectory
        return EvolutionTask(
            task_id      = str(uuid.uuid4())[:8],
            phase        = RoundPhase.CROSSOVER,
            direction_id = "crossover",
            round_idx    = self._current_round,
            parent_ids   = [p.trajectory_id for p in parents],
        )

    # ── Phase / round transitions ────────────────────────────────────────

    def _advance_phase(self) -> None:
        if self._current_phase == RoundPhase.ORIGINAL:
            if self.config.enable_mutation:
                self._current_phase = RoundPhase.MUTATION
                self._current_round = 1
            elif self.config.enable_crossover:
                self._current_phase = RoundPhase.CROSSOVER
                self._current_round = 1
            else:
                self._current_round = self.config.max_rounds  # done

        elif self._current_phase == RoundPhase.MUTATION:
            if self.config.enable_crossover:
                self._current_phase = RoundPhase.CROSSOVER
            else:
                self._current_round += 1
                if self._current_round < self.config.max_rounds:
                    self._current_phase = RoundPhase.MUTATION
                # else: done

        elif self._current_phase == RoundPhase.CROSSOVER:
            self._current_round += 1
            if self._current_round < self.config.max_rounds:
                if self.config.enable_mutation:
                    self._current_phase = RoundPhase.MUTATION
                else:
                    self._current_phase = RoundPhase.CROSSOVER

    def _is_complete(self) -> bool:
        return self._current_round >= self.config.max_rounds

    # ── Persistence ──────────────────────────────────────────────────────

    def _save_state(self) -> None:
        state = {
            "current_round":        self._current_round,
            "current_phase":        self._current_phase.value,
            "completed_directions": list(self._completed_directions),
        }
        try:
            self._state_path.write_text(json.dumps(state))
        except Exception as exc:
            logger.debug("Failed to save controller state: %s", exc)

    def _load_state(self) -> None:
        if not self._state_path.exists():
            return
        try:
            state = json.loads(self._state_path.read_text())
            self._current_round = state.get("current_round", 0)
            self._current_phase = RoundPhase(state.get("current_phase", "original"))
            self._completed_directions = set(state.get("completed_directions", []))
        except Exception as exc:
            logger.debug("Failed to load controller state: %s", exc)
