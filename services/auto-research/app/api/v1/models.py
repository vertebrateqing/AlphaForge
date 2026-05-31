"""Model training API endpoints.

Endpoints:
    POST /research/v1/models/train    → Submit model training job
    GET  /research/v1/models/{job_id} → Query training progress
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.models.schemas import JobResponse, ModelTrainingConfig, ModelTrainingStatus
from app.workers.model_trainer import get_status, train_model_task

router = APIRouter()


@router.post("/train", response_model=JobResponse)
async def submit_model_training(config: ModelTrainingConfig) -> JobResponse:
    """Submit an asynchronous model training job.

    Supported model types: ``lightgbm``, ``xgboost``, ``lstm``,
    ``transformer``, ``catboost``.

    The job runs the Qlib workflow:
    data preparation → feature engineering → model training →
    IC analysis → artifact storage → experiment recording.
    """
    task = train_model_task.delay(config.model_dump())
    return JobResponse(job_id=task.id, status="queued")


@router.get("/{job_id}", response_model=ModelTrainingStatus)
async def get_model_training_status(job_id: str) -> ModelTrainingStatus:
    """Query the progress and results of a model training job."""
    status = get_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Model training job '{job_id}' not found.")
    return status
