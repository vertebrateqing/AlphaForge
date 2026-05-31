"""Research/factor endpoints."""

from typing import Any

from fastapi import APIRouter

from app.schemas.research import FactorOut, TrainTaskCreate, TrainTaskOut

router = APIRouter()


@router.get("/factors", response_model=list[FactorOut])
def list_factors() -> list[FactorOut]:
    """List available factors."""
    return []


@router.post("/train", response_model=TrainTaskOut)
def submit_train_task(task_in: TrainTaskCreate) -> TrainTaskOut:
    """Submit a model training task."""
    return TrainTaskOut(
        id="placeholder",
        status="pending",
        model_type=task_in.model_type,
        dataset_id=task_in.dataset_id,
        hyperparams=task_in.hyperparams,
        created_at=None,  # type: ignore[arg-type]
    )
