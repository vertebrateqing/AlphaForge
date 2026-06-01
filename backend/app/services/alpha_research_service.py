"""Service facade for the AlphaResearch evolutionary factor discovery system."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.alpha_research.runner import AlphaResearchRunner, RunnerConfig
from app.alpha_research.evolution import EvolutionConfig
from app.alpha_research.trajectory import BacktestMetrics, StrategyTrajectory
from app.core.database import get_mongo_db

logger = logging.getLogger(__name__)

RUNS_COLLECTION = "alpha_research_runs"


def _get_client() -> Any | None:
    """Return Anthropic client if API key is configured."""
    try:
        import anthropic  # type: ignore[import]
        from app.config import settings
        api_key = getattr(settings, "anthropic_api_key", "")
        if not api_key:
            logger.warning("ANTHROPIC_API_KEY not set; LLM features disabled (fallback mode)")
            return None
        return anthropic.Anthropic(api_key=api_key)
    except ImportError:
        logger.warning("anthropic package not installed; install with: pip install anthropic")
        return None
    except Exception as exc:
        logger.warning("Failed to init Anthropic client: %s", exc)
        return None


def _get_db() -> Any:
    try:
        return get_mongo_db()
    except Exception:
        return None


class AlphaResearchService:
    """Manages alpha research runs: submit, poll, retrieve results."""

    def __init__(self) -> None:
        self._tasks: dict[str, dict[str, Any]] = {}   # in-memory fallback

    async def submit_run(
        self,
        research_directions: list[str],
        universe: list[str],
        start_date: str,
        end_date: str,
        num_directions: int = 3,
        max_rounds: int = 5,
        forward_days: int = 5,
        n_factors_per_traj: int = 2,
        target_rank_ic: float = 0.05,
    ) -> str:
        """Submit an async alpha research run. Returns run_id."""
        run_id = str(uuid.uuid4())
        doc: dict[str, Any] = {
            "run_id":     run_id,
            "status":     "running",
            "progress":   0,
            "message":    "Initializing evolution",
            "directions": research_directions,
            "universe":   universe,
            "start_date": start_date,
            "end_date":   end_date,
            "best_rank_ic": 0.0,
            "trajectories": [],
            "factor_library": [],
            "created_at": datetime.utcnow().isoformat(),
            "completed_at": None,
        }
        self._tasks[run_id] = doc
        db = _get_db()
        if db is not None:
            try:
                await db[RUNS_COLLECTION].insert_one(dict(doc))
            except Exception as exc:
                logger.warning("MongoDB insert failed: %s", exc)

        asyncio.create_task(self._run_evolution(
            run_id, research_directions, universe, start_date, end_date,
            num_directions, max_rounds, forward_days, n_factors_per_traj, target_rank_ic,
        ))
        return run_id

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        db = _get_db()
        if db is not None:
            try:
                doc = await db[RUNS_COLLECTION].find_one({"run_id": run_id}, {"_id": 0})
                if doc:
                    return doc
            except Exception:
                pass
        return self._tasks.get(run_id)

    async def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        db = _get_db()
        if db is not None:
            try:
                cursor = db[RUNS_COLLECTION].find(
                    {}, {"_id": 0, "trajectories": 0, "factor_library": 0}
                ).sort("created_at", -1).limit(limit)
                docs = await cursor.to_list(length=limit)
                if docs:
                    return docs
            except Exception:
                pass
        return list(self._tasks.values())[-limit:]

    async def get_factor_library(self, run_id: str) -> list[dict[str, Any]]:
        doc = await self.get_run(run_id)
        return doc.get("factor_library", []) if doc else []

    # ── Background task ─────────────────────────────────────────────────

    async def _run_evolution(
        self,
        run_id: str,
        research_directions: list[str],
        universe: list[str],
        start_date: str,
        end_date: str,
        num_directions: int,
        max_rounds: int,
        forward_days: int,
        n_factors_per_traj: int,
        target_rank_ic: float,
    ) -> None:
        db = _get_db()

        async def update(fields: dict[str, Any]) -> None:
            if run_id in self._tasks:
                self._tasks[run_id].update(fields)
            if db is not None:
                try:
                    await db[RUNS_COLLECTION].update_one(
                        {"run_id": run_id}, {"$set": fields}
                    )
                except Exception:
                    pass

        try:
            # Fetch market data
            await update({"message": "Fetching market data…", "progress": 5})
            bars_dict = await self._fetch_bars(universe, start_date, end_date)
            if not bars_dict:
                await update({"status": "failed", "message": "No market data available"})
                return

            await update({"message": f"Loaded {len(bars_dict)} stocks. Starting evolution…", "progress": 10})

            client = _get_client()
            runner_cfg = RunnerConfig(
                research_directions = research_directions,
                evolution = EvolutionConfig(
                    num_directions      = min(num_directions, len(research_directions)),
                    max_rounds          = max_rounds,
                    n_factors_per_traj  = n_factors_per_traj,
                    save_dir            = f"/tmp/alphaforge_ar_{run_id}",
                ),
                universe     = universe,
                start_date   = start_date,
                end_date     = end_date,
                forward_days = forward_days,
                target_rank_ic = target_rank_ic,
                save_dir     = f"/tmp/alphaforge_ar_{run_id}",
            )

            runner = AlphaResearchRunner.from_config(runner_cfg, bars_dict, client)

            total_tasks = max_rounds * num_directions
            completed   = 0
            trajectory_summaries: list[dict[str, Any]] = []
            best_rank_ic = 0.0

            async for update_obj in runner.run():
                completed += 1
                progress = 10 + int(85 * completed / max(total_tasks, 1))
                m = update_obj.metrics

                summary = {
                    "task_id":      update_obj.task_id,
                    "phase":        update_obj.phase,
                    "round":        update_obj.round_idx,
                    "direction":    update_obj.direction_id,
                    "hypothesis":   update_obj.hypothesis[:100],
                    "rank_ic":      m.rank_ic,
                    "ic_ir":        m.ic_ir,
                    "ann_ret":      m.annualized_return,
                    "feedback":     update_obj.feedback[:200],
                    "is_best":      update_obj.is_best,
                    "elapsed_s":    update_obj.elapsed_s,
                }
                trajectory_summaries.append(summary)
                if m.rank_ic > best_rank_ic:
                    best_rank_ic = m.rank_ic

                await update({
                    "progress":     progress,
                    "message":      f"[{update_obj.phase}] round={update_obj.round_idx} RankIC={m.rank_ic:.4f}",
                    "best_rank_ic": best_rank_ic,
                    "trajectories": trajectory_summaries[-50:],  # last 50
                })

            factor_library = runner.export_factor_library()
            await update({
                "progress": 95,
                "message":  f"Evolution done (RankIC={best_rank_ic:.4f}). Running full backtest…",
            })

            # ── Pipeline: register factors → train LightGBM → full backtest ──
            pipeline_metrics: dict[str, Any] = {}
            pipeline_score: float = 0.0
            try:
                # Determine train/test split: last 2 months of data = test
                import calendar as _cal
                from datetime import date as _date
                _today = _date.today()
                _tm = _today.month - 2
                _ty = _today.year + (_tm - 1) // 12
                _tm = (_tm - 1) % 12 + 1
                _ld = _cal.monthrange(_ty, _tm)[1]
                _train_end = _date(_ty, _tm, min(_today.day, _ld)).strftime("%Y-%m-%d")

                pipeline_result = await runner.run_pipeline(
                    backtest_start = end_date[:4] + "-01-01",   # use data start as backtest start
                    backtest_end   = end_date,
                    train_end_date = _train_end,
                    top_n          = runner_cfg.evolution.num_directions * 3,
                    min_rank_ic    = 0.02,
                )
                pipeline_metrics = pipeline_result.backtest_metrics
                pipeline_score   = pipeline_result.objective_score
                logger.info("Pipeline result: %s", pipeline_result.summary())
            except Exception as pe:
                logger.warning("Pipeline backtest failed (non-fatal): %s", pe)

            await update({
                "status":           "completed",
                "progress":         100,
                "message": (
                    f"Done. Best RankIC={best_rank_ic:.4f}  "
                    f"Backtest Sharpe={pipeline_metrics.get('sharpe_ratio', 0):.3f}  "
                    f"Ann={pipeline_metrics.get('annualized_return', 0):+.1%}  "
                    f"MDD={pipeline_metrics.get('max_drawdown', 0):.1%}"
                ),
                "best_rank_ic":     best_rank_ic,
                "trajectories":     trajectory_summaries,
                "factor_library":   factor_library,
                "backtest_metrics": pipeline_metrics,
                "pipeline_score":   pipeline_score,
                "completed_at":     datetime.utcnow().isoformat(),
            })

        except Exception as exc:
            logger.error("Alpha research run %s failed: %s", run_id, exc, exc_info=True)
            await update({
                "status":  "failed",
                "message": str(exc),
                "completed_at": datetime.utcnow().isoformat(),
            })

    async def _fetch_bars(
        self, universe: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        from app.services.data_service import DataService
        data_svc = DataService()
        bars_dict: dict[str, pd.DataFrame] = {}
        for sym in universe:
            try:
                bars = await data_svc.get_bars(sym, start, end)
                if bars and len(bars) >= 60:
                    bars_dict[sym] = pd.DataFrame([b.model_dump() for b in bars])
            except Exception as exc:
                logger.debug("Failed to fetch %s: %s", sym, exc)
        return bars_dict
