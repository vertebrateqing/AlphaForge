"""Research schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class FactorOut(BaseModel):
    """Factor info response."""

    name: str
    description: str | None = None
    category: str | None = None
    params_schema: dict[str, Any] | None = None


class TrainTaskCreate(BaseModel):
    """Create model training task request."""

    model_type: str
    dataset_id: str
    hyperparams: dict[str, Any] | None = None


class TrainTaskOut(TrainTaskCreate):
    """Training task response."""

    id: str
    status: str
    metrics: dict[str, Any] | None = None
    model_path: str | None = None
    created_at: datetime
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}
