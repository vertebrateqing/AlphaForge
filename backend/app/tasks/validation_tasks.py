"""Celery tasks for factor validation."""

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


@celery_app.task(name="validation_tasks.validate_factor_task", bind=True)
def validate_factor_task(
    self: object,
    task_id: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Celery task: run the full factor validation pipeline.

    Args:
        task_id: Pre-created task ID.
        config: Dict matching ValidationRequest fields:
            factor_name, experiment_id, universe, start_date, end_date, forward_days.

    Returns:
        Dict with ``task_id``, ``status``, and optionally ``report_id``.
    """

    async def _execute() -> dict[str, Any]:
        from app.schemas.validation import ValidationRequest
        from app.services.validation_service import ValidationService

        svc = ValidationService()

        req = ValidationRequest(
            factor_name=config.get("factor_name"),
            experiment_id=config.get("experiment_id"),
            universe=config.get("universe", []),
            start_date=config.get("start_date", "2023-01-01"),
            end_date=config.get("end_date", "2023-12-31"),
            forward_days=config.get("forward_days", 5),
        )

        try:
            # Run validation inline (not via submit, to keep it in this task)
            from app.core.database import get_mongo_db
            from app.validation.validator import FactorValidator

            try:
                db = get_mongo_db()
            except Exception:
                db = None

            from app.research.experiment_tracker import ExperimentTracker
            from app.research.factor_store import FactorStore
            from app.research.model_trainer import ModelTrainer
            from app.services.data_service import DataService

            factor_store = FactorStore(db)
            tracker = ExperimentTracker(db)
            try:
                from app.config import settings
                models_dir = settings.models_dir
            except Exception:
                models_dir = "/tmp/alphaforge_models"

            trainer = ModelTrainer(tracker, factor_store, models_dir=models_dir)
            data_svc = DataService()
            validator = FactorValidator(factor_store, trainer, data_svc, db)

            report = await validator.validate(
                factor_name=req.factor_name,
                experiment_id=req.experiment_id,
                universe=req.universe,
                start_date=req.start_date,
                end_date=req.end_date,
                forward_days=req.forward_days,
            )

            # Update task record
            if db is not None:
                try:
                    from datetime import datetime
                    await db["validation_tasks"].update_one(
                        {"task_id": task_id},
                        {
                            "$set": {
                                "status": "completed",
                                "report_id": report.report_id,
                                "completed_at": datetime.utcnow().isoformat(),
                            }
                        },
                        upsert=True,
                    )
                except Exception:
                    pass

            return {
                "task_id": task_id,
                "status": "completed",
                "report_id": report.report_id,
                "overall_verdict": report.overall_verdict,
            }

        except Exception as exc:
            logger.error("validate_factor_task %s failed: %s", task_id, exc, exc_info=True)
            return {"task_id": task_id, "status": "failed", "error": str(exc)}

    try:
        return _run_async(_execute())  # type: ignore[return-value]
    except Exception as exc:
        logger.error("validate_factor_task outer error: %s", exc)
        return {"task_id": task_id, "status": "failed", "error": str(exc)}
