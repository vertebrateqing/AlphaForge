"""Auto-Research Service: automated factor discovery and model training."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any

import pandas as pd

from app.research.experiment_tracker import ExperimentTracker
from app.research.factor_store import FactorStore
from app.research.model_trainer import ModelTrainer

logger = logging.getLogger(__name__)

AUTO_RESEARCH_COLLECTION = "auto_research_tasks"


class AutoResearchService:
    """Automated factor discovery and model improvement pipeline."""

    def __init__(
        self,
        factor_store: FactorStore,
        experiment_tracker: ExperimentTracker,
        model_trainer: ModelTrainer,
        db: Any = None,
    ) -> None:
        self._factor_store = factor_store
        self._tracker = experiment_tracker
        self._trainer = model_trainer
        self._db = db
        self._tasks: dict[str, dict[str, Any]] = {}

    async def submit_auto_research(
        self,
        experiment_name: str,
        universe: list[str],
        start_date: str,
        end_date: str,
        model_types: list[str] | None = None,
        auto_factor_selection: bool = True,
    ) -> str:
        """Submit an auto-research task. Returns task_id."""
        task_id = str(uuid.uuid4())
        task_doc: dict[str, Any] = {
            "task_id": task_id,
            "status": "pending",
            "progress": 0,
            "message": "Task queued",
            "experiment_name": experiment_name,
            "universe": universe,
            "start_date": start_date,
            "end_date": end_date,
            "model_types": model_types or ["lightgbm"],
            "auto_factor_selection": auto_factor_selection,
            "best_experiment_id": None,
            "results": {},
            "created_at": datetime.utcnow().isoformat(),
        }
        self._tasks[task_id] = task_doc

        if self._db is not None:
            try:
                await self._db[AUTO_RESEARCH_COLLECTION].insert_one({**task_doc})
            except Exception as exc:
                logger.warning("Auto-research task persist failed: %s", exc)

        asyncio.create_task(
            self._run_auto_research(
                task_id, experiment_name, universe, start_date, end_date,
                model_types or ["lightgbm"], auto_factor_selection
            )
        )
        return task_id

    async def get_task_status(self, task_id: str) -> dict[str, Any] | None:
        """Get auto-research task status."""
        if self._db is not None:
            try:
                doc = await self._db[AUTO_RESEARCH_COLLECTION].find_one(
                    {"task_id": task_id}, {"_id": 0}
                )
                if doc:
                    return doc
            except Exception:
                pass
        return self._tasks.get(task_id)

    async def _update_task(self, task_id: str, updates: dict[str, Any]) -> None:
        if task_id in self._tasks:
            self._tasks[task_id].update(updates)
        if self._db is not None:
            try:
                await self._db[AUTO_RESEARCH_COLLECTION].update_one(
                    {"task_id": task_id}, {"$set": updates}
                )
            except Exception:
                pass

    async def _run_auto_research(
        self,
        task_id: str,
        experiment_name: str,
        universe: list[str],
        start_date: str,
        end_date: str,
        model_types: list[str],
        auto_factor_selection: bool,
    ) -> None:
        """Main auto-research pipeline."""
        try:
            await self._update_task(task_id, {"status": "running", "progress": 5, "message": "Fetching market data..."})

            # Fetch market data for universe
            from app.services.data_service import DataService
            data_svc = DataService()

            all_bars: list[pd.DataFrame] = []
            for i, symbol in enumerate(universe):
                bars = await data_svc.get_bars(symbol, start_date, end_date)
                if bars:
                    df = pd.DataFrame([b.model_dump() for b in bars])
                    df["symbol"] = symbol
                    all_bars.append(df)
                progress = 5 + int(30 * (i + 1) / len(universe))
                await self._update_task(task_id, {"progress": progress, "message": f"Fetched {symbol} ({i+1}/{len(universe)})"})

            if not all_bars:
                raise ValueError("No market data available for auto-research")

            # Use the first symbol's bars as primary for factor computation
            primary_bars = all_bars[0]

            # Factor selection
            all_factor_names = [f["name"] for f in self._factor_store.list_factors()]

            if auto_factor_selection and len(primary_bars) > 30:
                await self._update_task(task_id, {"progress": 40, "message": "Computing factor IC scores..."})
                selected_factors = await self._select_factors_by_ic(all_factor_names, primary_bars)
            else:
                selected_factors = all_factor_names[:8]  # use top 8 built-ins

            await self._update_task(task_id, {
                "progress": 50,
                "message": f"Selected {len(selected_factors)} factors. Starting training..."
            })

            # Train models
            best_experiment_id = None
            best_ic = -float("inf")
            experiment_ids: list[str] = []

            for i, model_type in enumerate(model_types):
                exp_name = f"{experiment_name}_{model_type}"
                experiment_id = await self._tracker.create_experiment(
                    name=exp_name,
                    model_type=model_type,
                    hyperparams={},
                    dataset_config={
                        "universe": universe,
                        "start_date": start_date,
                        "end_date": end_date,
                        "factor_names": selected_factors,
                    },
                    tags=["auto_research", model_type],
                )
                experiment_ids.append(experiment_id)

                try:
                    progress = 50 + int(40 * (i + 1) / len(model_types))
                    await self._update_task(task_id, {
                        "progress": progress,
                        "message": f"Training {model_type} model..."
                    })

                    metrics = await self._trainer.train(
                        experiment_id=experiment_id,
                        model_type=model_type,
                        factor_names=selected_factors,
                        bars_df=primary_bars,
                    )

                    await self._tracker.log_metrics(experiment_id, metrics)
                    if metrics.get("model_path"):
                        await self._tracker.log_artifact(experiment_id, "model", metrics["model_path"])
                    await self._tracker.update_status(experiment_id, "completed")

                    ic = metrics.get("ic", 0.0)
                    if ic > best_ic:
                        best_ic = ic
                        best_experiment_id = experiment_id

                except Exception as exc:
                    logger.error("Training failed for %s: %s", model_type, exc)
                    await self._tracker.update_status(experiment_id, "failed")

            results: dict[str, Any] = {
                "experiment_ids": experiment_ids,
                "selected_factors": selected_factors,
                "best_ic": best_ic,
                "num_models_trained": len(experiment_ids),
            }

            await self._update_task(task_id, {
                "status": "completed",
                "progress": 100,
                "message": f"Auto-research complete. Best IC: {best_ic:.4f}",
                "best_experiment_id": best_experiment_id,
                "results": results,
                "completed_at": datetime.utcnow().isoformat(),
            })

        except Exception as exc:
            logger.error("Auto-research task %s failed: %s", task_id, exc, exc_info=True)
            await self._update_task(task_id, {
                "status": "failed",
                "progress": 0,
                "message": str(exc),
                "completed_at": datetime.utcnow().isoformat(),
            })

    async def _select_factors_by_ic(
        self, factor_names: list[str], bars_df: pd.DataFrame, top_n: int = 8
    ) -> list[str]:
        """Select top factors by IC score."""
        ic_scores: dict[str, float] = {}
        for name in factor_names:
            try:
                ic_result = self._factor_store.compute_ic(name, bars_df)
                ic_scores[name] = abs(ic_result.get("ic", 0.0))
            except Exception:
                ic_scores[name] = 0.0

        sorted_factors = sorted(ic_scores.items(), key=lambda x: x[1], reverse=True)
        selected = [name for name, _ in sorted_factors[:top_n] if ic_scores[name] > 0.01]
        # Always include at least some factors
        if len(selected) < 3:
            selected = [name for name, _ in sorted_factors[:max(top_n, 5)]]
        return selected

    async def get_factor_ic_report(
        self,
        factor_names: list[str],
        bars_df: pd.DataFrame,
        forward_days: int = 5,
    ) -> list[dict[str, Any]]:
        """Compute IC report for a list of factors."""
        results = []
        for name in factor_names:
            try:
                ic_result = self._factor_store.compute_ic(name, bars_df, forward_days)
                results.append({
                    "factor_name": name,
                    **ic_result,
                })
            except Exception as exc:
                results.append({
                    "factor_name": name,
                    "ic": 0.0,
                    "icir": 0.0,
                    "rank_ic": 0.0,
                    "rank_icir": 0.0,
                    "error": str(exc),
                })
        return results
