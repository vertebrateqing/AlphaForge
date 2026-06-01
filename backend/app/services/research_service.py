"""Research service: orchestrates factors, training, and auto-research."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any

import pandas as pd

from app.core.database import get_mongo_db
from app.research.auto_research import AutoResearchService
from app.research.experiment_tracker import ExperimentTracker
from app.research.factor_store import FactorStore
from app.research.model_trainer import ModelTrainer
from app.schemas.research import (
    AutoResearchConfig,
    AutoResearchStatus,
    ExperimentComparisonResult,
    ExperimentRecord,
    FactorICReport,
    FactorICRequest,
    FactorOut,
    TrainTaskCreate,
    TrainTaskOut,
)

logger = logging.getLogger(__name__)

TRAIN_TASKS_COLLECTION = "train_tasks"


def _get_db() -> Any:
    try:
        return get_mongo_db()
    except Exception:
        return None


def _build_components() -> tuple[FactorStore, ExperimentTracker, ModelTrainer, AutoResearchService]:
    db = _get_db()
    factor_store = FactorStore(db)
    tracker = ExperimentTracker(db)
    try:
        from app.config import settings
        models_dir = settings.models_dir
    except Exception:
        models_dir = "/tmp/alphaforge_models"
    trainer = ModelTrainer(tracker, factor_store, models_dir=models_dir)
    auto_svc = AutoResearchService(factor_store, tracker, trainer, db)
    return factor_store, tracker, trainer, auto_svc


class ResearchService:
    """High-level facade for the research subsystem."""

    def __init__(self) -> None:
        self._factor_store, self._tracker, self._trainer, self._auto_svc = _build_components()
        self._train_tasks: dict[str, dict[str, Any]] = {}

    async def list_factors(self, category: str | None = None) -> list[FactorOut]:
        """List all registered factors.

        Prefers Qlib Alpha158 names when Qlib data is available; falls back to
        the in-memory FactorStore registry otherwise.
        """
        # Try Qlib first
        try:
            from app.config import settings
            from app.research.qlib_factor_store import ALPHA158_FIELDS, QlibFactorStore

            qfs = QlibFactorStore(qlib_dir=settings.qlib_data_dir)
            if qfs.is_ready:
                return [
                    FactorOut(
                        name=n,
                        category="price_volume",
                        description=f"Qlib Alpha158 factor: {n}",
                        params_schema=None,
                    )
                    for n in ALPHA158_FIELDS
                    if category is None or category == "price_volume"
                ]
        except Exception:
            pass

        # Fallback: existing behavior
        metas = self._factor_store.list_factors(category)
        return [
            FactorOut(
                name=m["name"],
                description=m.get("description"),
                category=m.get("category"),
                params_schema=m.get("params_schema"),
            )
            for m in metas
        ]

    async def compute_factor_ic(self, req: FactorICRequest) -> list[FactorICReport]:
        """Compute IC statistics for requested factors."""
        from app.services.data_service import DataService
        data_svc = DataService()

        # Use first symbol in universe for IC computation
        symbol = req.universe[0] if req.universe else "600519"
        bars = await data_svc.get_bars(symbol, req.start_date, req.end_date)
        if not bars:
            return [
                FactorICReport(factor_name=n, error="No market data available")
                for n in req.factor_names
            ]

        bars_df = pd.DataFrame([b.model_dump() for b in bars])
        results = await self._auto_svc.get_factor_ic_report(
            req.factor_names, bars_df, req.forward_days
        )
        return [FactorICReport(**r) for r in results]

    async def submit_train_task(self, task_in: TrainTaskCreate) -> TrainTaskOut:
        """Submit a model training task asynchronously."""
        task_id = str(uuid.uuid4())
        now = datetime.utcnow()
        task_doc: dict[str, Any] = {
            "task_id": task_id,
            "status": "pending",
            "experiment_id": None,
            "metrics": None,
            "model_type": task_in.model_type,
            "factor_names": task_in.factor_names,
            "universe": task_in.universe,
            "start_date": task_in.start_date,
            "end_date": task_in.end_date,
            "hyperparams": task_in.hyperparams,
            "experiment_name": task_in.experiment_name,
            "created_at": now,
            "completed_at": None,
        }
        self._train_tasks[task_id] = task_doc

        db = _get_db()
        if db is not None:
            try:
                await db[TRAIN_TASKS_COLLECTION].insert_one({**task_doc})
            except Exception as exc:
                logger.warning("Train task persist failed: %s", exc)

        asyncio.create_task(self._run_train_task(task_id, task_in))

        return TrainTaskOut(
            task_id=task_id,
            status="pending",
            created_at=now,
        )

    async def _run_train_task(self, task_id: str, task_in: TrainTaskCreate) -> None:
        """Execute training in background."""
        db = _get_db()
        try:
            await self._update_train_task(task_id, {"status": "running"})

            from app.services.data_service import DataService
            data_svc = DataService()

            # Use first symbol for training
            symbol = task_in.universe[0] if task_in.universe else "600519"
            bars = await data_svc.get_bars(symbol, task_in.start_date, task_in.end_date)
            if not bars:
                raise ValueError(f"No market data for {symbol}")

            bars_df = pd.DataFrame([b.model_dump() for b in bars])

            # Determine factors
            factor_names = task_in.factor_names
            if not factor_names:
                factor_names = [f["name"] for f in self._factor_store.list_factors()][:8]

            # Create experiment
            experiment_id = await self._tracker.create_experiment(
                name=task_in.experiment_name,
                model_type=task_in.model_type,
                hyperparams=task_in.hyperparams or {},
                dataset_config={
                    "universe": task_in.universe,
                    "start_date": task_in.start_date,
                    "end_date": task_in.end_date,
                    "factor_names": factor_names,
                },
            )

            metrics = await self._trainer.train(
                experiment_id=experiment_id,
                model_type=task_in.model_type,
                factor_names=factor_names,
                bars_df=bars_df,
                hyperparams=task_in.hyperparams,
            )

            await self._tracker.log_metrics(experiment_id, metrics)
            if metrics.get("model_path"):
                await self._tracker.log_artifact(experiment_id, "model", metrics["model_path"])
            await self._tracker.update_status(experiment_id, "completed")

            updates = {
                "status": "completed",
                "experiment_id": experiment_id,
                "metrics": metrics,
                "completed_at": datetime.utcnow(),
            }
            await self._update_train_task(task_id, updates)

        except Exception as exc:
            logger.error("Train task %s failed: %s", task_id, exc, exc_info=True)
            await self._update_train_task(task_id, {
                "status": "failed",
                "error": str(exc),
                "completed_at": datetime.utcnow(),
            })

    async def _update_train_task(self, task_id: str, updates: dict[str, Any]) -> None:
        if task_id in self._train_tasks:
            self._train_tasks[task_id].update(updates)
        db = _get_db()
        if db is not None:
            try:
                await db[TRAIN_TASKS_COLLECTION].update_one(
                    {"task_id": task_id}, {"$set": updates}
                )
            except Exception:
                pass

    async def get_train_task(self, task_id: str) -> TrainTaskOut | None:
        """Get training task status."""
        db = _get_db()
        if db is not None:
            try:
                doc = await db[TRAIN_TASKS_COLLECTION].find_one({"task_id": task_id}, {"_id": 0})
                if doc:
                    return TrainTaskOut(
                        task_id=doc["task_id"],
                        status=doc["status"],
                        experiment_id=doc.get("experiment_id"),
                        metrics=doc.get("metrics"),
                        created_at=doc.get("created_at"),
                        completed_at=doc.get("completed_at"),
                    )
            except Exception:
                pass
        doc = self._train_tasks.get(task_id)
        if not doc:
            return None
        return TrainTaskOut(
            task_id=doc["task_id"],
            status=doc["status"],
            experiment_id=doc.get("experiment_id"),
            metrics=doc.get("metrics"),
            created_at=doc.get("created_at"),
            completed_at=doc.get("completed_at"),
        )

    async def list_experiments(
        self, model_type: str | None = None, tags: list[str] | None = None
    ) -> list[ExperimentRecord]:
        """List all experiments."""
        docs = await self._tracker.list_experiments(model_type=model_type, tags=tags)
        return [_doc_to_experiment(d) for d in docs]

    async def get_experiment(self, experiment_id: str) -> ExperimentRecord | None:
        """Get experiment by ID."""
        try:
            doc = await self._tracker.get_experiment(experiment_id)
            return _doc_to_experiment(doc)
        except Exception:
            return None

    async def submit_auto_research(self, config: AutoResearchConfig) -> str:
        """Submit an auto-research task."""
        return await self._auto_svc.submit_auto_research(
            experiment_name=config.experiment_name,
            universe=config.universe if config.universe else ["600519"],
            start_date=config.start_date,
            end_date=config.end_date,
            model_types=config.model_types,
            auto_factor_selection=config.auto_factor_selection,
        )

    async def get_auto_research_status(self, task_id: str) -> AutoResearchStatus | None:
        """Get auto-research task status."""
        doc = await self._auto_svc.get_task_status(task_id)
        if not doc:
            return None
        return AutoResearchStatus(
            task_id=doc["task_id"],
            status=doc["status"],
            progress=doc.get("progress", 0),
            message=doc.get("message", ""),
            best_experiment_id=doc.get("best_experiment_id"),
            results=doc.get("results"),
            created_at=doc.get("created_at"),
            completed_at=doc.get("completed_at"),
        )

    async def compare_experiments(
        self, experiment_ids: list[str]
    ) -> ExperimentComparisonResult:
        """Compare multiple experiments by metrics."""
        experiments = []
        for eid in experiment_ids:
            exp = await self.get_experiment(eid)
            if exp:
                experiments.append(exp)

        if not experiments:
            return ExperimentComparisonResult(experiments=[], comparison_metrics={})

        # Build comparison table
        comparison: dict[str, Any] = {}
        metric_keys = ["ic", "icir", "rank_ic", "rank_icir", "annualized_return"]
        for key in metric_keys:
            comparison[key] = {
                exp.experiment_id: exp.metrics.get(key, 0.0)
                for exp in experiments
            }

        best_by_ic = max(experiments, key=lambda e: e.metrics.get("ic", 0.0), default=None)
        if best_by_ic:
            comparison["best_experiment_id"] = best_by_ic.experiment_id
            comparison["best_ic"] = best_by_ic.metrics.get("ic", 0.0)

        return ExperimentComparisonResult(
            experiments=experiments,
            comparison_metrics=comparison,
        )


def _doc_to_experiment(doc: dict[str, Any]) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id=doc.get("experiment_id", ""),
        name=doc.get("name", ""),
        model_type=doc.get("model_type", ""),
        hyperparams=doc.get("hyperparams", {}),
        dataset_config=doc.get("dataset_config", {}),
        metrics=doc.get("metrics", {}),
        artifacts=doc.get("artifacts", {}),
        tags=doc.get("tags", []),
        status=doc.get("status", "running"),
        created_at=doc.get("created_at"),
        completed_at=doc.get("completed_at"),
    )
