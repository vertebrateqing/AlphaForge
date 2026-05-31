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
