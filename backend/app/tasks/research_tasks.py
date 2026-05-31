"""Celery tasks for research model training and auto-research."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.celery_app import celery_app

logger = logging.getLogger(__name__)


def _run_async(coro: object) -> object:
    """Execute an async coroutine in a fresh event loop."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)  # type: ignore[arg-type]
    finally:
        loop.close()


@celery_app.task(name="research_tasks.train_model_task", bind=True)
def train_model_task(self: object, task_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Celery task: train a model and persist results.

    Args:
        task_id: Pre-created task ID.
        config: Dict with keys: experiment_id, model_type, factor_names,
                universe, start_date, end_date, hyperparams.

    Returns:
        Dict with ``task_id``, ``status``, and ``metrics``.
    """
    from app.research.auto_research import AutoResearchService
    from app.research.experiment_tracker import ExperimentTracker
    from app.research.factor_store import FactorStore
    from app.research.model_trainer import ModelTrainer

    async def _execute() -> dict[str, Any]:
        from app.core.database import get_mongo_db
        from app.services.data_service import DataService
        import pandas as pd

        try:
            db = get_mongo_db()
        except Exception:
            db = None

        fs = FactorStore(db)
        tracker = ExperimentTracker(db)
        try:
            from app.config import settings
            models_dir = settings.models_dir
        except Exception:
            models_dir = "/tmp/alphaforge_models"

        trainer = ModelTrainer(tracker, fs, models_dir=models_dir)
        data_svc = DataService()

        experiment_id = config.get("experiment_id", task_id)
        model_type = config.get("model_type", "lightgbm")
        factor_names = config.get("factor_names", [])
        universe = config.get("universe", ["600519"])
        start_date = config.get("start_date", "2022-01-01")
        end_date = config.get("end_date", "2024-12-31")
        hyperparams = config.get("hyperparams", {})

        if not factor_names:
            factor_names = [f["name"] for f in fs.list_factors()][:8]

        symbol = universe[0] if universe else "600519"
        bars = await data_svc.get_bars(symbol, start_date, end_date)
        if not bars:
            return {"task_id": task_id, "status": "failed", "error": "No market data"}

        bars_df = pd.DataFrame([b.model_dump() for b in bars])

        try:
            metrics = await trainer.train(
                experiment_id=experiment_id,
                model_type=model_type,
                factor_names=factor_names,
                bars_df=bars_df,
                hyperparams=hyperparams,
            )
            await tracker.log_metrics(experiment_id, metrics)
            if metrics.get("model_path"):
                await tracker.log_artifact(experiment_id, "model", metrics["model_path"])
            await tracker.update_status(experiment_id, "completed")

            # Update task doc
            if db is not None:
                try:
                    from datetime import datetime
                    await db["research_tasks"].update_one(
                        {"task_id": task_id},
                        {
                            "$set": {
                                "status": "completed",
                                "metrics": metrics,
                                "completed_at": datetime.utcnow().isoformat(),
                            }
                        },
                    )
                except Exception:
                    pass

            return {"task_id": task_id, "status": "completed", "metrics": metrics}

        except Exception as exc:
            await tracker.update_status(experiment_id, "failed")
            return {"task_id": task_id, "status": "failed", "error": str(exc)}

    try:
        return _run_async(_execute())  # type: ignore[return-value]
    except Exception as exc:
        logger.error("train_model_task failed: %s", exc)
        return {"task_id": task_id, "status": "failed", "error": str(exc)}


@celery_app.task(name="research_tasks.auto_research_task", bind=True)
def auto_research_task(self: object, task_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Celery task: run the full auto-research pipeline.

    Args:
        task_id: Pre-created auto-research task ID.
        config: Dict with keys from ``AutoResearchConfig``.

    Returns:
        Dict with ``task_id``, ``status``, and summary ``results``.
    """
    async def _execute() -> dict[str, Any]:
        from app.schemas.research import AutoResearchConfig
        from app.services.research_service import ResearchService

        svc = ResearchService()

        # The auto-research service was already started with submit_auto_research
        # which creates an asyncio task. Here we just poll until done.
        import asyncio

        for _ in range(600):  # max 10 min (1s * 600)
            status_doc = await svc.get_auto_research_status(task_id)
            if status_doc is None:
                # Task not found, run it
                auto_config = AutoResearchConfig(**config)
                await svc.submit_auto_research(auto_config)
                break
            if status_doc.status in ("completed", "failed"):
                return {
                    "task_id": task_id,
                    "status": status_doc.status,
                    "best_experiment_id": status_doc.best_experiment_id,
                    "results": status_doc.results,
                }
            await asyncio.sleep(1)

        return {"task_id": task_id, "status": "timeout"}

    try:
        return _run_async(_execute())  # type: ignore[return-value]
    except Exception as exc:
        logger.error("auto_research_task failed: %s", exc)
        return {"task_id": task_id, "status": "failed", "error": str(exc)}
