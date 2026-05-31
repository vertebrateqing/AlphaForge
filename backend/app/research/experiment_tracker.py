"""Experiment tracking for ML model training."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

EXPERIMENTS_COLLECTION = "research_experiments"


class ExperimentNotFoundError(Exception):
    pass


class ExperimentTracker:
    """Persist experiment metadata, hyperparameters, metrics, and artifact paths."""

    def __init__(self, db: Any = None) -> None:
        self._db = db
        self._memory: dict[str, dict[str, Any]] = {}  # fallback in-memory store

    async def create_experiment(
        self,
        name: str,
        model_type: str,
        hyperparams: dict[str, Any],
        dataset_config: dict[str, Any],
        tags: list[str] | None = None,
    ) -> str:
        """Create a new experiment record. Returns experiment_id (UUID)."""
        experiment_id = str(uuid.uuid4())
        doc: dict[str, Any] = {
            "experiment_id": experiment_id,
            "name": name,
            "model_type": model_type,
            "hyperparams": hyperparams,
            "dataset_config": dataset_config,
            "metrics": {},
            "artifacts": {},
            "tags": tags or [],
            "status": "running",
            "created_at": datetime.utcnow(),
            "completed_at": None,
        }
        self._memory[experiment_id] = doc
        if self._db is not None:
            try:
                await self._db[EXPERIMENTS_COLLECTION].insert_one({**doc})
            except Exception as exc:
                logger.warning("ExperimentTracker.create_experiment DB error: %s", exc)
        return experiment_id

    async def log_metrics(self, experiment_id: str, metrics: dict[str, Any]) -> None:
        """Log training/validation/test metrics."""
        if experiment_id in self._memory:
            self._memory[experiment_id]["metrics"].update(metrics)
        if self._db is not None:
            try:
                await self._db[EXPERIMENTS_COLLECTION].update_one(
                    {"experiment_id": experiment_id},
                    {"$set": {"metrics": self._memory.get(experiment_id, {}).get("metrics", metrics)}},
                )
            except Exception as exc:
                logger.warning("ExperimentTracker.log_metrics DB error: %s", exc)

    async def log_artifact(self, experiment_id: str, artifact_type: str, path: str) -> None:
        """Log a model file or other artifact path."""
        if experiment_id in self._memory:
            self._memory[experiment_id]["artifacts"][artifact_type] = path
        if self._db is not None:
            try:
                await self._db[EXPERIMENTS_COLLECTION].update_one(
                    {"experiment_id": experiment_id},
                    {"$set": {f"artifacts.{artifact_type}": path}},
                )
            except Exception as exc:
                logger.warning("ExperimentTracker.log_artifact DB error: %s", exc)

    async def update_status(self, experiment_id: str, status: str) -> None:
        """Update experiment status."""
        update: dict[str, Any] = {"status": status}
        if status in ("completed", "failed"):
            update["completed_at"] = datetime.utcnow()
        if experiment_id in self._memory:
            self._memory[experiment_id].update(update)
        if self._db is not None:
            try:
                await self._db[EXPERIMENTS_COLLECTION].update_one(
                    {"experiment_id": experiment_id}, {"$set": update}
                )
            except Exception as exc:
                logger.warning("ExperimentTracker.update_status DB error: %s", exc)

    async def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Retrieve full experiment record by ID."""
        if self._db is not None:
            try:
                doc = await self._db[EXPERIMENTS_COLLECTION].find_one(
                    {"experiment_id": experiment_id}, {"_id": 0}
                )
                if doc:
                    return doc
            except Exception as exc:
                logger.warning("ExperimentTracker.get_experiment DB error: %s", exc)

        if experiment_id in self._memory:
            return self._memory[experiment_id]
        raise ExperimentNotFoundError(f"Experiment {experiment_id!r} not found")

    async def list_experiments(
        self,
        model_type: str | None = None,
        tags: list[str] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List experiments with optional filtering."""
        if self._db is not None:
            try:
                query: dict[str, Any] = {}
                if model_type:
                    query["model_type"] = model_type
                if tags:
                    query["tags"] = {"$all": tags}
                cursor = (
                    self._db[EXPERIMENTS_COLLECTION]
                    .find(query, {"_id": 0})
                    .sort("created_at", -1)
                    .limit(limit)
                )
                docs = await cursor.to_list(length=limit)
                if docs:
                    return docs
            except Exception as exc:
                logger.warning("ExperimentTracker.list_experiments DB error: %s", exc)

        # Fallback to memory
        results = list(self._memory.values())
        if model_type:
            results = [r for r in results if r.get("model_type") == model_type]
        if tags:
            results = [r for r in results if all(t in r.get("tags", []) for t in tags)]
        results.sort(key=lambda x: x.get("created_at", datetime.min), reverse=True)
        return results[:limit]
