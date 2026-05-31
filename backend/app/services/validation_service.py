"""Validation service: facade between API and core validation modules."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any

from app.core.database import get_mongo_db
from app.research.experiment_tracker import ExperimentTracker
from app.research.factor_store import FactorStore
from app.research.model_trainer import ModelTrainer
from app.schemas.validation import ValidationReport, ValidationRequest
from app.validation.validator import FactorValidator

logger = logging.getLogger(__name__)

VALIDATION_COLLECTION = "validation_reports"
VALIDATION_TASKS_COLLECTION = "validation_tasks"


def _get_db() -> Any:
    try:
        return get_mongo_db()
    except Exception:
        return None


def _build_validator(db: Any) -> FactorValidator:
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
    return FactorValidator(factor_store, trainer, data_svc, db)


class ValidationService:
    """High-level facade for the factor validation subsystem."""

    def __init__(self) -> None:
        # In-memory task registry (fallback if MongoDB unavailable)
        self._tasks: dict[str, dict[str, Any]] = {}
        self._reports: dict[str, ValidationReport] = {}

    async def submit_validation(self, req: ValidationRequest) -> str:
        """Submit a validation task asynchronously.

        Args:
            req: ValidationRequest.

        Returns:
            task_id string.
        """
        task_id = str(uuid.uuid4())
        now = datetime.utcnow()
        task_doc: dict[str, Any] = {
            "task_id": task_id,
            "status": "pending",
            "report_id": None,
            "created_at": now,
            "completed_at": None,
            "error": None,
        }
        self._tasks[task_id] = task_doc

        db = _get_db()
        if db is not None:
            try:
                await db[VALIDATION_TASKS_COLLECTION].insert_one({**task_doc})
            except Exception as exc:
                logger.warning("Task persist failed: %s", exc)

        asyncio.create_task(self._run_validation(task_id, req))
        return task_id

    async def _run_validation(self, task_id: str, req: ValidationRequest) -> None:
        """Execute validation in background."""
        db = _get_db()
        try:
            await self._update_task(task_id, {"status": "running"})

            validator = _build_validator(db)
            report = await validator.validate(
                factor_name=req.factor_name,
                experiment_id=req.experiment_id,
                universe=req.universe,
                start_date=req.start_date,
                end_date=req.end_date,
                forward_days=req.forward_days,
            )

            self._reports[report.report_id] = report
            await self._update_task(
                task_id,
                {
                    "status": "completed",
                    "report_id": report.report_id,
                    "completed_at": datetime.utcnow(),
                },
            )
        except Exception as exc:
            logger.error("Validation task %s failed: %s", task_id, exc, exc_info=True)
            await self._update_task(
                task_id,
                {
                    "status": "failed",
                    "error": str(exc),
                    "completed_at": datetime.utcnow(),
                },
            )

    async def _update_task(self, task_id: str, updates: dict[str, Any]) -> None:
        if task_id in self._tasks:
            self._tasks[task_id].update(updates)
        db = _get_db()
        if db is not None:
            try:
                await db[VALIDATION_TASKS_COLLECTION].update_one(
                    {"task_id": task_id}, {"$set": updates}
                )
            except Exception:
                pass

    async def get_report(self, report_id: str) -> ValidationReport | None:
        """Retrieve a validation report by ID."""
        # Check in-memory first
        if report_id in self._reports:
            return self._reports[report_id]

        db = _get_db()
        if db is not None:
            try:
                doc = await db[VALIDATION_COLLECTION].find_one(
                    {"report_id": report_id}, {"_id": 0}
                )
                if doc:
                    # Parse datetime
                    if isinstance(doc.get("created_at"), str):
                        doc["created_at"] = datetime.fromisoformat(doc["created_at"])
                    return ValidationReport(**doc)
            except Exception as exc:
                logger.warning("Failed to fetch report %s: %s", report_id, exc)
        return None

    async def list_reports(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent validation report summaries."""
        summaries: list[dict[str, Any]] = []

        # In-memory reports
        for r in list(self._reports.values())[-limit:]:
            summaries.append({
                "report_id": r.report_id,
                "factor_name": r.factor_name,
                "experiment_id": r.experiment_id,
                "overall_verdict": r.overall_verdict,
                "start_date": r.start_date,
                "end_date": r.end_date,
                "created_at": r.created_at.isoformat(),
            })

        db = _get_db()
        if db is not None:
            try:
                cursor = db[VALIDATION_COLLECTION].find(
                    {},
                    {
                        "_id": 0,
                        "report_id": 1,
                        "factor_name": 1,
                        "experiment_id": 1,
                        "overall_verdict": 1,
                        "start_date": 1,
                        "end_date": 1,
                        "created_at": 1,
                    },
                ).sort("created_at", -1).limit(limit)
                docs = await cursor.to_list(length=limit)
                if docs:
                    summaries = docs  # prefer DB records
            except Exception as exc:
                logger.warning("Failed to list reports from MongoDB: %s", exc)

        return summaries
