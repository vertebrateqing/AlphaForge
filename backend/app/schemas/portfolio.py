"""Portfolio schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class PortfolioBase(BaseModel):
    """Base portfolio schema."""

    name: str
    config_json: dict[str, Any]
    status: str = "active"


class PortfolioCreate(PortfolioBase):
    """Create portfolio request."""

    pass


class PortfolioUpdate(BaseModel):
    """Update portfolio request."""

    name: str | None = None
    config_json: dict[str, Any] | None = None
    status: str | None = None


class PortfolioOut(PortfolioBase):
    """Portfolio response."""

    id: int
    created_at: datetime
    updated_at: datetime | None = None

    model_config = {"from_attributes": True}
