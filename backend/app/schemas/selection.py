"""Pydantic schemas for the selection module."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FilterConfig(BaseModel):
    """Hard filter configuration."""

    exclude_st: bool = True
    exclude_suspended: bool = True
    min_price: float = 2.0
    max_price: float = 500.0
    min_turnover_million: float = 3000.0  # CNY 3000万/day
    max_recent_return_5d: float = 0.25
    min_listing_days: int = 365


class FactorWeight(BaseModel):
    """Weight assigned to a single factor."""

    name: str
    weight: float = 1.0
    direction: int = 1  # +1 higher=better, -1 lower=better


class ScoreConfig(BaseModel):
    """Scoring configuration."""

    mode: Literal["factor", "ml", "hybrid"] = "factor"
    factor_weights: list[FactorWeight] = Field(default_factory=list)
    experiment_id: str | None = None
    hybrid_alpha: float = 0.5  # weight of ML score in hybrid


class SelectionConfig(BaseModel):
    """Full selection pipeline configuration."""

    filter_config: FilterConfig = Field(default_factory=FilterConfig)
    score_config: ScoreConfig = Field(default_factory=ScoreConfig)
    top_n: int = 10
    weight_scheme: Literal["equal", "score_proportional"] = "equal"


class StockRank(BaseModel):
    """Ranked stock with score and portfolio weight."""

    symbol: str
    rank: int
    score: float
    weight: float


class SelectionResult(BaseModel):
    """Result of a full selection run."""

    as_of_date: str
    universe_size: int
    filtered_size: int
    selected: list[StockRank]


class SelectionConfigDoc(BaseModel):
    """Persisted selection config document."""

    config_id: str = ""
    name: str
    universe: str = "csi300"
    filter_config: FilterConfig = Field(default_factory=FilterConfig)
    score_config: ScoreConfig = Field(default_factory=ScoreConfig)
    top_n: int = 10
    weight_scheme: Literal["equal", "score_proportional"] = "equal"


class SelectionRunRequest(BaseModel):
    """Request body for POST /selection/run."""

    universe: list[str]
    config: SelectionConfig = Field(default_factory=SelectionConfig)
    as_of_date: str | None = None
