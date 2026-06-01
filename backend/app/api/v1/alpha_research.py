"""Alpha Research API endpoints — evolutionary factor discovery."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.alpha_research_service import AlphaResearchService

router = APIRouter()
_svc = AlphaResearchService()


class AlphaResearchRunRequest(BaseModel):
    research_directions: list[str] = Field(
        default=[
            "Momentum and trend following in price action",
            "Volume and liquidity signals",
            "Volatility and risk regime factors",
        ],
        description="Research directions to explore (1 direction per evolution branch)",
    )
    universe:    list[str] = Field(default=["600519", "000001", "000858", "601318", "600036"])
    start_date:  str = "2022-01-01"
    end_date:    str = "2025-12-31"
    num_directions:     int = Field(default=3, ge=1, le=6)
    max_rounds:         int = Field(default=5, ge=1, le=20)
    forward_days:       int = Field(default=5, ge=1, le=20)
    n_factors_per_traj: int = Field(default=2, ge=1, le=3)
    target_rank_ic:     float = Field(default=0.05, ge=0.0, le=1.0)


@router.post("/run", status_code=202)
async def submit_run(req: AlphaResearchRunRequest) -> dict[str, str]:
    """Submit an evolutionary factor discovery run."""
    run_id = await _svc.submit_run(
        research_directions = req.research_directions,
        universe            = req.universe,
        start_date          = req.start_date,
        end_date            = req.end_date,
        num_directions      = req.num_directions,
        max_rounds          = req.max_rounds,
        forward_days        = req.forward_days,
        n_factors_per_traj  = req.n_factors_per_traj,
        target_rank_ic      = req.target_rank_ic,
    )
    return {"run_id": run_id}


@router.get("/runs", response_model=list[dict[str, Any]])
async def list_runs(limit: int = 20) -> list[dict[str, Any]]:
    """List all alpha research runs."""
    return await _svc.list_runs(limit=limit)


@router.get("/runs/{run_id}", response_model=dict[str, Any])
async def get_run(run_id: str) -> dict[str, Any]:
    """Get status and results of a run."""
    doc = await _svc.get_run(run_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return doc


@router.get("/runs/{run_id}/factors", response_model=list[dict[str, Any]])
async def get_factor_library(run_id: str) -> list[dict[str, Any]]:
    """Get all discovered factors from a completed run."""
    doc = await _svc.get_run(run_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return doc.get("factor_library", [])
