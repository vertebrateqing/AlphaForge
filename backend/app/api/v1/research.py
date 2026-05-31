"""Research/factor/model training endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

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
from app.services.research_service import ResearchService

router = APIRouter()
_svc = ResearchService()


@router.get("/factors", response_model=list[FactorOut])
async def list_factors(category: str | None = None) -> list[FactorOut]:
    """List all registered factors, optionally filtered by category."""
    return await _svc.list_factors(category=category)


@router.post("/factors/ic", response_model=list[FactorICReport])
async def compute_factor_ic(req: FactorICRequest) -> list[FactorICReport]:
    """Compute IC/ICIR statistics for specified factors and universe."""
    if not req.factor_names:
        raise HTTPException(status_code=422, detail="factor_names must not be empty")
    if not req.universe:
        raise HTTPException(status_code=422, detail="universe must not be empty")
    return await _svc.compute_factor_ic(req)


@router.post("/train", response_model=TrainTaskOut, status_code=202)
async def submit_train_task(task_in: TrainTaskCreate) -> TrainTaskOut:
    """Submit a model training task. Returns task_id for polling."""
    return await _svc.submit_train_task(task_in)


@router.get("/train/{task_id}", response_model=TrainTaskOut)
async def get_train_task(task_id: str) -> TrainTaskOut:
    """Get training task status by ID."""
    task = await _svc.get_train_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Train task {task_id!r} not found")
    return task


@router.get("/experiments", response_model=list[ExperimentRecord])
async def list_experiments(
    model_type: str | None = None,
) -> list[ExperimentRecord]:
    """List all experiments with optional filtering."""
    return await _svc.list_experiments(model_type=model_type)


@router.post("/experiments/compare", response_model=ExperimentComparisonResult)
async def compare_experiments(
    body: dict[str, list[str]],
) -> ExperimentComparisonResult:
    """Compare multiple experiments by metrics.

    Note: this endpoint must appear BEFORE /experiments/{experiment_id}
    to avoid FastAPI routing conflicts.
    """
    experiment_ids = body.get("experiment_ids", [])
    if not experiment_ids:
        raise HTTPException(status_code=422, detail="experiment_ids must not be empty")
    return await _svc.compare_experiments(experiment_ids)


@router.get("/experiments/{experiment_id}", response_model=ExperimentRecord)
async def get_experiment(experiment_id: str) -> ExperimentRecord:
    """Get full experiment record by ID."""
    exp = await _svc.get_experiment(experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id!r} not found")
    return exp


@router.post("/auto-research", status_code=202)
async def submit_auto_research(config: AutoResearchConfig) -> dict[str, str]:
    """Submit an auto-research pipeline task."""
    task_id = await _svc.submit_auto_research(config)
    return {"task_id": task_id}


@router.get("/auto-research/{task_id}", response_model=AutoResearchStatus)
async def get_auto_research_status(task_id: str) -> AutoResearchStatus:
    """Get auto-research task status and progress."""
    status = await _svc.get_auto_research_status(task_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Auto-research task {task_id!r} not found")
    return status
