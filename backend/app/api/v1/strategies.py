"""Strategy CRUD endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.schemas.strategy import (
    StrategyConfigCreate,
    StrategyConfigOut,
    StrategyRegistryOut,
)
from app.services.strategy_service import StrategyNotFoundError, StrategyService

router = APIRouter()
_svc = StrategyService()

# Ensure built-ins are loaded at startup
try:
    from app.strategy.registry import StrategyRegistry
    StrategyRegistry().load_builtin()
except Exception:
    pass


@router.get("", response_model=list[StrategyRegistryOut])
def list_strategies() -> list[StrategyRegistryOut]:
    """List all registered strategies with their parameter schemas."""
    metas = _svc._registry.list_all()
    return [
        StrategyRegistryOut(
            strategy_id=m.strategy_id,
            name=m.name,
            description=m.description,
            source=m.source,
            params_schema=[p.model_dump() for p in m.params_schema],
            tags=m.tags,
        )
        for m in metas
    ]


@router.get("/configs", response_model=list[StrategyConfigOut])
async def list_strategy_configs() -> list[StrategyConfigOut]:
    """List all saved strategy configurations."""
    return await _svc.list_strategy_configs()


@router.post("/configs", response_model=StrategyConfigOut, status_code=201)
async def create_strategy_config(data: StrategyConfigCreate) -> StrategyConfigOut:
    """Save a strategy configuration for later use."""
    # Validate strategy exists
    try:
        _svc._registry.get(data.strategy_name)
    except StrategyNotFoundError:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "STRATEGY_NOT_FOUND",
                "message": f"Strategy '{data.strategy_name}' not in registry",
            },
        )
    return await _svc.create_strategy_config(data)


@router.delete("/configs/{config_id}")
async def delete_strategy_config(config_id: str) -> dict[str, Any]:
    """Delete a saved strategy configuration."""
    deleted = await _svc.delete_strategy_config(config_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail={"code": "CONFIG_NOT_FOUND", "message": f"Config '{config_id}' not found"},
        )
    return {"deleted": True, "config_id": config_id}


@router.get("/{name}", response_model=StrategyRegistryOut)
def get_strategy_schema(name: str) -> StrategyRegistryOut:
    """Get a single strategy's metadata and parameter schema."""
    try:
        data = _svc.get_strategy(name)
    except StrategyNotFoundError:
        raise HTTPException(
            status_code=404,
            detail={"code": "STRATEGY_NOT_FOUND", "message": f"Strategy '{name}' not found"},
        )
    cls = _svc._registry.get(name)
    params_schema: list[Any] = []
    try:
        params_schema = cls.get_param_schema()
    except Exception:
        pass
    return StrategyRegistryOut(
        strategy_id=name,
        name=name,
        description=cls.__doc__ or "",
        params_schema=[p.model_dump() for p in params_schema],
    )


@router.post("/{name}/grid-search")
async def run_grid_search(
    name: str,
    param_grid: dict[str, list[Any]],
    backtest_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run parameter grid search for a strategy.

    Args:
        name: Strategy ID.
        param_grid: Mapping of param name -> list of candidate values.
        backtest_config: Backtest configuration (start_date, end_date, etc.).
    """
    try:
        _svc._registry.get(name)
    except StrategyNotFoundError:
        raise HTTPException(
            status_code=404,
            detail={"code": "STRATEGY_NOT_FOUND", "message": f"Strategy '{name}' not found"},
        )
    results = await _svc.run_grid_search(name, param_grid, backtest_config)
    return results
