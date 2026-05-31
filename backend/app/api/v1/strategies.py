"""Strategy CRUD endpoints."""

from typing import Any

from fastapi import APIRouter

from app.schemas.strategy import StrategyCreate, StrategyOut, StrategyUpdate

router = APIRouter()


@router.get("", response_model=list[StrategyOut])
def list_strategies() -> list[StrategyOut]:
    """List all strategies."""
    return []


@router.post("", response_model=StrategyOut)
def create_strategy(strategy_in: StrategyCreate) -> StrategyOut:
    """Register a new strategy."""
    # TODO: implement strategy creation
    return StrategyOut(id=1, created_at=None, **strategy_in.model_dump())  # type: ignore[arg-type]


@router.get("/{strategy_id}", response_model=StrategyOut)
def get_strategy(strategy_id: int) -> StrategyOut | None:
    """Get a strategy by ID."""
    return None


@router.put("/{strategy_id}", response_model=StrategyOut)
def update_strategy(strategy_id: int, strategy_in: StrategyUpdate) -> StrategyOut | None:
    """Update a strategy."""
    return None


@router.delete("/{strategy_id}")
def delete_strategy(strategy_id: int) -> dict[str, Any]:
    """Delete a strategy."""
    return {"deleted": True}
