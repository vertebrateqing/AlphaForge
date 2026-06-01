"""AlphaResearch Runner: top-level entry point for evolutionary factor discovery.

Orchestrates the full pipeline:
  1. Controller decides next task (Original / Mutation / Crossover)
  2. LLM generates hypothesis (via mutation/crossover operators or direct prompt)
  3. FactorCoder generates Python factor code from hypothesis
  4. FactorEvaluator computes IC/RankIC on historical bars
  5. FeedbackGenerator produces structured feedback
  6. Trajectory is stored; controller advances state
  7. Repeat until max_rounds reached or early-stop triggered

Usage:
    runner = AlphaResearchRunner.from_config(cfg, bars_dict, client)
    async for update in runner.run():
        print(update)
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import pandas as pd

from app.alpha_research.evaluator import FactorEvaluator
from app.alpha_research.factor_coder import FactorCoder
from app.alpha_research.feedback import FeedbackGenerator
from app.alpha_research.hypothesis_generator import HypothesisContext, HypothesisGenerator
from app.alpha_research.trajectory import (
    BacktestMetrics,
    FactorSpec,
    RoundPhase,
    StrategyTrajectory,
    TrajectoryPool,
)
from app.alpha_research.evolution import (
    EvolutionConfig,
    EvolutionController,
    EvolutionTask,
    MutationOperator,
    CrossoverOperator,
)

logger = logging.getLogger(__name__)


@dataclass
class RunnerConfig:
    """Configuration for one full evolution run."""
    # Research seed directions (user-provided or auto-generated)
    research_directions: list[str] = field(default_factory=lambda: [
        "Momentum and trend following in price action",
        "Volume and liquidity signals",
        "Volatility and risk regime factors",
    ])

    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)

    # Data settings
    universe:     list[str] = field(default_factory=list)
    start_date:   str = "2022-01-01"
    end_date:     str = "2025-12-31"
    forward_days: int = 5

    # Early stopping
    target_rank_ic:  float = 0.05   # stop if best RankIC exceeds this
    min_ic_win_rate: float = 0.55

    # Output
    save_dir: str = "/tmp/alphaforge_alpha_research"


@dataclass
class ProgressUpdate:
    """Emitted after each trajectory completes."""
    task_id:       str
    phase:         str
    round_idx:     int
    direction_id:  str
    hypothesis:    str
    metrics:       BacktestMetrics
    feedback:      str
    elapsed_s:     float
    is_best:       bool
    controller_summary: dict[str, Any]


class AlphaResearchRunner:
    """Runs the full evolutionary factor discovery loop."""

    def __init__(
        self,
        config: RunnerConfig,
        bars_dict: dict[str, pd.DataFrame],
        anthropic_client: Any | None = None,
    ) -> None:
        self.config    = config
        self.bars_dict = bars_dict

        # Initialise components
        self.coder     = FactorCoder(anthropic_client)
        self.evaluator = FactorEvaluator(forward_days=config.forward_days)
        self.feedback  = FeedbackGenerator(anthropic_client)
        self.mutation  = MutationOperator(anthropic_client)
        self.crossover = CrossoverOperator(anthropic_client)
        self.hyp_gen   = HypothesisGenerator(anthropic_client, max_history_rounds=6)

        ec = config.evolution
        ec.save_dir = config.save_dir
        ec.num_directions = len(config.research_directions)
        ec.forward_days   = config.forward_days
        self.pool       = TrajectoryPool(Path(config.save_dir) / "pool.json")
        self.controller = EvolutionController(ec, pool=self.pool)

        # Optional quality gate and factor library (created when save_dir is set)
        if config.save_dir:
            from app.alpha_research.quality_gate import FactorQualityGate
            from app.alpha_research.factor_library import FactorLibrary
            from app.research.factor_store import FactorStore
            # Use with_builtins() so quality gate can check redundancy against built-in factors
            self.quality_gate = FactorQualityGate(FactorStore.with_builtins(db=None), anthropic_client)
            lib_path = Path(config.save_dir) / "factor_library.json"
            self.factor_library = FactorLibrary(lib_path)

    # ── Public API ──────────────────────────────────────────────────────

    async def run(self) -> AsyncIterator[ProgressUpdate]:
        """Run the evolution loop, yielding progress updates."""
        logger.info("Starting AlphaResearch evolution: %d directions, %d rounds",
                    self.config.evolution.num_directions,
                    self.config.evolution.max_rounds)

        while not self.controller.is_complete():
            task = self.controller.get_next_task()
            if task is None:
                break

            t0 = time.time()
            traj = await self._execute_task(task)
            elapsed = round(time.time() - t0, 1)

            self.controller.report_complete(traj)

            best = self.controller.best_trajectory()
            is_best = best is not None and best.trajectory_id == traj.trajectory_id

            yield ProgressUpdate(
                task_id           = task.task_id,
                phase             = task.phase.value,
                round_idx         = task.round_idx,
                direction_id      = task.direction_id,
                hypothesis        = traj.hypothesis,
                metrics           = traj.metrics,
                feedback          = traj.feedback,
                elapsed_s         = elapsed,
                is_best           = is_best,
                controller_summary= self.controller.summary(),
            )

            # Early stopping
            if traj.metrics.rank_ic >= self.config.target_rank_ic:
                logger.info(
                    "Early stop: RankIC=%.4f >= target=%.4f",
                    traj.metrics.rank_ic, self.config.target_rank_ic,
                )
                break

        logger.info("Evolution complete. Summary: %s", self.controller.summary())

    def best_factors(self) -> list[FactorSpec]:
        """Return the factors from the best trajectory."""
        best = self.controller.best_trajectory()
        return best.factors if best else []

    async def run_pipeline(
        self,
        backtest_start: str = "2024-01-01",
        backtest_end:   str = "2026-03-31",
        train_end_date: str = "2025-06-01",
        top_n:          int = 10,
        min_rank_ic:    float = 0.02,
    ) -> Any:
        """Run full pipeline: evolve factors → register → train → backtest.

        Call this AFTER run() has completed.
        Returns PipelineResult with IC metrics + full backtest metrics.
        """
        from app.alpha_research.pipeline import AlphaResearchPipeline, PipelineConfig

        cfg = PipelineConfig(
            min_rank_ic      = min_rank_ic,
            train_end_date   = train_end_date,
            backtest_start   = backtest_start,
            backtest_end     = backtest_end,
            top_n            = top_n,
            merge_with_builtins = True,
        )
        pipeline = AlphaResearchPipeline(cfg, self.bars_dict)
        trajectories = self.pool.all_trajectories()
        return await pipeline.run(trajectories)

    def export_factor_library(self) -> list[dict[str, Any]]:
        """Export all valid trajectories as a factor library (JSON-serialisable)."""
        return [
            {
                "name":       f.name,
                "description": f.description,
                "hypothesis": f.hypothesis,
                "expression": f.expression,
                "code":       f.code,
                "rank_ic":    t.metrics.rank_ic,
                "ic_ir":      t.metrics.ic_ir,
                "phase":      t.phase.value,
                "trajectory_id": t.trajectory_id,
            }
            for t in self.pool.all_trajectories()
            if t.metrics.is_valid()
            for f in t.factors
        ]

    # ── Task execution ───────────────────────────────────────────────────

    async def _execute_task(self, task: EvolutionTask) -> StrategyTrajectory:
        """Execute one task: generate hypothesis → code → evaluate → feedback."""
        hypothesis, reasoning, observation = self._build_hypothesis(task)

        # Generate factor code
        sample_bars = next(iter(self.bars_dict.values()), pd.DataFrame())
        loop = asyncio.get_event_loop()
        factors: list[FactorSpec] = await loop.run_in_executor(
            None,
            lambda: self.coder.generate(
                hypothesis,
                reasoning,
                n_factors=self.config.evolution.n_factors_per_traj,
                sample_bars=sample_bars,
            ),
        )

        # Quality gate filtering (before evaluation)
        if factors and hasattr(self, "quality_gate"):
            sample_bars = next(iter(self.bars_dict.values()), pd.DataFrame())
            filtered: list[FactorSpec] = []
            for f in factors:
                try:
                    qr = self.quality_gate.check(f, sample_bars)
                    if qr.severity != "critical":
                        filtered.append(f)
                    else:
                        logger.info(
                            "Quality gate rejected factor '%s' (critical): %s",
                            f.name, qr.complexity_feedback or qr.redundancy_feedback,
                        )
                except Exception as qe:
                    logger.warning("Quality gate error for '%s': %s", f.name, qe)
                    filtered.append(f)  # include on error (warn mode default)
            factors = filtered

        # Evaluate factors
        if factors and self.bars_dict:
            primary = factors[0]
            metrics: BacktestMetrics = await loop.run_in_executor(
                None,
                lambda: self.evaluator.evaluate(primary, self.bars_dict),
            )
        else:
            metrics = BacktestMetrics()

        # Build trajectory (needed for feedback)
        traj_id = StrategyTrajectory.make_id(
            task.direction_id, task.round_idx, task.phase
        )
        traj = StrategyTrajectory(
            trajectory_id = traj_id,
            direction_id  = task.direction_id,
            round_idx     = task.round_idx,
            phase         = task.phase,
            hypothesis    = hypothesis,
            reasoning     = reasoning,
            observation   = observation,
            factors       = factors,
            metrics       = metrics,
            parent_ids    = task.parent_ids,
        )

        # Generate feedback
        best = self.controller.best_trajectory()
        best_metrics = best.metrics if best else None
        fb_result = await loop.run_in_executor(
            None,
            lambda: self.feedback.generate(traj, best_metrics),
        )
        traj.feedback = fb_result.to_text()

        # Add factors to persistent library
        if hasattr(self, "factor_library"):
            from app.alpha_research.factor_library import FactorRecord
            import hashlib
            from datetime import datetime
            now_iso = datetime.utcnow().isoformat()
            for f in traj.factors:
                fid = hashlib.md5((f.name + f.expression).encode()).hexdigest()
                self.factor_library.add(FactorRecord(
                    factor_id        = fid,
                    name             = f.name,
                    expression       = f.expression,
                    code             = f.code,
                    description      = f.description,
                    hypothesis       = traj.hypothesis,
                    category         = "llm_generated",
                    trajectory_id    = traj.trajectory_id,
                    parent_ids       = traj.parent_ids,
                    evolution_phase  = traj.phase.value,
                    round_idx        = traj.round_idx,
                    rank_ic          = traj.metrics.rank_ic,
                    ic_ir            = traj.metrics.ic_ir,
                    backtest_sharpe  = 0.0,
                    backtest_mdd     = 0.0,
                    n_eval_dates     = traj.metrics.n_dates,
                    quality_passed   = True,
                    quality_severity = "none",
                    created_at       = now_iso,
                    updated_at       = now_iso,
                ))

        logger.info(
            "[%s round=%d dir=%s] RankIC=%.4f ICIR=%.3f | %s",
            task.phase.value, task.round_idx, task.direction_id,
            metrics.rank_ic, metrics.ic_ir, hypothesis[:60],
        )
        return traj

    def _build_hypothesis(
        self, task: EvolutionTask
    ) -> tuple[str, str, str]:
        """Derive hypothesis from task context.

        Returns (hypothesis, reasoning, observation).
        """
        # Build HypothesisContext history from guidance (populated by controller)
        history_dicts: list[dict[str, Any]] = task.guidance.get("history", [])
        history = [HypothesisContext(**d) for d in history_dicts]

        if task.phase == RoundPhase.ORIGINAL:
            idx = int(task.direction_id) % len(self.config.research_directions)
            direction = self.config.research_directions[idx]
            result = self.hyp_gen.generate(
                research_direction=direction,
                history=history,
                phase="original",
            )
            return (
                result.hypothesis,
                result.concise_justification,
                result.concise_observation,
            )

        if task.phase == RoundPhase.MUTATION:
            parent_id = task.parent_ids[0] if task.parent_ids else None
            parent = self.pool.get(parent_id) if parent_id else None
            parent_hyp = parent.hypothesis if parent else ""

            if parent is None:
                # Fallback: treat as original
                idx = int(task.direction_id) % len(self.config.research_directions)
                seed = self.config.research_directions[idx]
                return seed, "Mutation fallback (no parent)", ""

            # Try mutation operator first; fall back to HypothesisGenerator
            try:
                result_dict = self.mutation.generate(parent)
                hyp = result_dict.get("hypothesis", "")
                if hyp:
                    return (
                        hyp,
                        result_dict.get("reasoning", ""),
                        result_dict.get("observation", ""),
                    )
            except Exception as exc:
                logger.debug("Mutation operator failed: %s", exc)

            # HypothesisGenerator with history context
            idx = int(task.direction_id) % len(self.config.research_directions)
            direction = self.config.research_directions[idx]
            gen_result = self.hyp_gen.generate(
                research_direction=direction,
                history=history,
                phase="mutation",
                parent_hypothesis=parent_hyp,
            )
            return (
                gen_result.hypothesis,
                gen_result.concise_justification,
                gen_result.concise_observation,
            )

        if task.phase == RoundPhase.CROSSOVER:
            parents = [
                p for pid in task.parent_ids
                if (p := self.pool.get(pid)) is not None
            ]
            if len(parents) < 2:
                # Fallback
                return "Hybrid momentum-volume strategy", "Crossover fallback", ""
            result = self.crossover.generate(parents)
            return (
                result.get("hypothesis", ""),
                result.get("fusion_logic", ""),
                result.get("innovation", ""),
            )

        return "Explore market alpha", "", ""

    # ── Factory ──────────────────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        config: RunnerConfig,
        bars_dict: dict[str, pd.DataFrame],
        anthropic_client: Any | None = None,
    ) -> "AlphaResearchRunner":
        return cls(config, bars_dict, anthropic_client)
