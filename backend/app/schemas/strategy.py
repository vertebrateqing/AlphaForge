"""Strategy schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class StrategyBase(BaseModel):
    """Base strategy schema."""

    name: str
    description: str | None = None
    strategy_type: str
    params_schema: dict[str, Any] | None = None


class StrategyCreate(StrategyBase):
    """Create strategy request."""

    code: str | None = None


class StrategyUpdate(BaseModel):
    """Update strategy request."""

    name: str | None = None
    description: str | None = None
    params_schema: dict[str, Any] | None = None
    code: str | None = None


class StrategyOut(StrategyBase):
    """Strategy response."""

    id: int
    created_at: datetime
    updated_at: datetime | None = None

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Strategy Config (persisted user-saved strategy configurations)
# ---------------------------------------------------------------------------


class StrategyConfigCreate(BaseModel):
    """Request to save a strategy configuration."""

    strategy_name: str
    config_name: str
    params: dict[str, Any] = {}
    description: str | None = None
    tags: list[str] = []


class StrategyConfigOut(BaseModel):
    """Saved strategy configuration response."""

    config_id: str
    strategy_name: str
    config_name: str
    params: dict[str, Any]
    description: str | None = None
    tags: list[str] = []
    created_at: datetime
    updated_at: datetime | None = None


class StrategyRegistryOut(BaseModel):
    """Strategy metadata from the registry."""

    strategy_id: str
    name: str
    description: str = ""
    source: str = "built_in"
    params_schema: list[dict[str, Any]] = []
    tags: list[str] = []
