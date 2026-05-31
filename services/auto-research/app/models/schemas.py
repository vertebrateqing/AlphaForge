"""Pydantic schemas for Auto-Research API requests and responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Common
# ------------------------------------------------------------------

class JobResponse(BaseModel):
    """Generic async job submission response."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    message: str = "Job submitted successfully."


# ------------------------------------------------------------------
# Factor Mining
# ------------------------------------------------------------------

class FactorMiningConfig(BaseModel):
    """Configuration for a factor mining job."""

    universe: list[str] = Field(
        default_factory=list,
        description="List of stock symbols (e.g. ['000001.SZ', ...]). Empty = use default universe.",
    )
    start_date: str = Field(default="2020-01-01", description="Start date (YYYY-MM-DD).")
    end_date: str = Field(default="2024-12-31", description="End date (YYYY-MM-DD).")
    max_factors: int = Field(default=50, ge=1, le=500, description="Maximum factors to return.")
    use_llm: bool = Field(default=False, description="Whether to use LLM for idea generation.")
    template_categories: list[str] = Field(
        default_factory=lambda: ["price_volume", "microstructure"],
        description="Factor categories to mine.",
    )


class FactorMiningResult(BaseModel):
    """Result payload for a completed factor mining job."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    factors: list[dict[str, Any]] = Field(default_factory=list)
    ic_summary: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


class FactorMiningStatus(BaseModel):
    """Status query response for a factor mining job."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    current_step: str = ""
    result: Optional[FactorMiningResult] = None
    error_message: Optional[str] = None


# ------------------------------------------------------------------
# Model Training
# ------------------------------------------------------------------

class ModelTrainingConfig(BaseModel):
    """Configuration for a model training job."""

    model_type: Literal["lightgbm", "xgboost", "lstm", "transformer", "catboost"] = "lightgbm"
    features: list[str] = Field(
        default_factory=list,
        description="Feature list. Empty = use handler default (Alpha158/Alpha360).",
    )
    label_horizon: int = Field(default=5, ge=1, le=252, description="Forecast horizon in days.")
    universe: list[str] = Field(default_factory=list, description="Stock universe symbols.")
    start_date: str = Field(default="2020-01-01")
    end_date: str = Field(default="2024-12-31")
    fit_start_date: str = Field(default="2020-01-01")
    fit_end_date: str = Field(default="2022-12-31")
    handler_class: Literal["Alpha158", "Alpha360", "CustomHandler"] = "Alpha158"
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    experiment_name: str = Field(default="auto_research_experiment")
    tags: list[str] = Field(default_factory=list)


class ModelTrainingResult(BaseModel):
    """Result payload for a completed model training job."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    experiment_id: Optional[str] = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


class ModelTrainingStatus(BaseModel):
    """Status query response for a model training job."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    current_step: str = ""
    result: Optional[ModelTrainingResult] = None
    error_message: Optional[str] = None


# ------------------------------------------------------------------
# Strategy Generation
# ------------------------------------------------------------------

class StrategyGenerationConfig(BaseModel):
    """Configuration for strategy code generation."""

    model_artifact_id: str = Field(description="Artifact ID of the trained model.")
    factor_ids: list[str] = Field(default_factory=list, description="Selected factor IDs to include.")
    strategy_name: str = Field(default="generated_alpha", description="Class name for the generated strategy.")
    template: Literal["ml_alpha", "ensemble"] = "ml_alpha"


class GeneratedStrategy(BaseModel):
    """Result payload for a generated strategy."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    strategy_code: str = ""
    strategy_name: str = ""
    artifact_path: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


# ------------------------------------------------------------------
# Experiments
# ------------------------------------------------------------------

class ExperimentRecord(BaseModel):
    """Lightweight experiment summary for listing."""

    experiment_id: str
    name: str
    model_type: str
    status: Literal["running", "completed", "failed"]
    tags: list[str] = Field(default_factory=list)
    created_at: datetime
    completed_at: Optional[datetime] = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class ExperimentListResponse(BaseModel):
    """Paginated experiment list response."""

    total: int
    experiments: list[ExperimentRecord]
