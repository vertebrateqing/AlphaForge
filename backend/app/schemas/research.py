"""Research schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class FactorOut(BaseModel):
    """Factor info response."""

    name: str
    description: str | None = None
    category: str | None = None
    params_schema: dict[str, Any] | None = None


class FactorICReport(BaseModel):
    """Factor IC statistics."""

    factor_name: str
    ic: float = 0.0
    icir: float = 0.0
    rank_ic: float = 0.0
    rank_icir: float = 0.0
    error: str | None = None


class FactorICRequest(BaseModel):
    """Request IC computation for factors."""

    factor_names: list[str]
    universe: list[str]
    start_date: str
    end_date: str
    forward_days: int = 5


class TrainTaskCreate(BaseModel):
    """Create model training task request."""

    model_type: Literal["lightgbm", "xgboost", "lstm", "transformer"] = "lightgbm"
    factor_names: list[str] = Field(default_factory=list)
    universe: list[str] = Field(default_factory=list)
    start_date: str = "2022-01-01"
    end_date: str = "2024-12-31"
    hyperparams: dict[str, Any] | None = None
    experiment_name: str = "experiment"
    # Legacy fields
    dataset_id: str | None = None


class TrainTaskOut(BaseModel):
    """Training task response."""

    task_id: str
    status: str
    experiment_id: str | None = None
    metrics: dict[str, Any] | None = None
    created_at: datetime | None = None
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}


class AutoResearchConfig(BaseModel):
    """Auto-research task configuration."""

    experiment_name: str
    universe: list[str] = Field(default_factory=list)
    start_date: str = "2022-01-01"
    end_date: str = "2024-12-31"
    model_types: list[str] = Field(default_factory=lambda: ["lightgbm"])
    auto_factor_selection: bool = True


class AutoResearchStatus(BaseModel):
    """Auto-research task status."""

    task_id: str
    status: str  # pending, running, completed, failed
    progress: int = 0
    message: str = ""
    best_experiment_id: str | None = None
    results: dict[str, Any] | None = None
    created_at: str | None = None
    completed_at: str | None = None


class ExperimentRecord(BaseModel):
    """Full experiment record."""

    experiment_id: str
    name: str
    model_type: str
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    dataset_config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    status: str = "running"
    created_at: datetime | None = None
    completed_at: datetime | None = None


class ExperimentComparisonResult(BaseModel):
    """Comparison of multiple experiments."""

    experiments: list[ExperimentRecord]
    comparison_metrics: dict[str, Any] = Field(default_factory=dict)
