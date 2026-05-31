"""Factor mining API endpoints.

Endpoints:
    POST /research/v1/factors/mine     → Submit factor mining job
    GET  /research/v1/factors/{job_id} → Query mining progress and results
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.models.schemas import FactorMiningConfig, FactorMiningStatus, JobResponse
from app.workers.factor_miner import get_status, mine_factors_task

router = APIRouter()


@router.post("/mine", response_model=JobResponse)
async def submit_factor_mining_job(config: FactorMiningConfig) -> JobResponse:
    """Submit an asynchronous factor mining job.

    The job runs the RD-Agent-inspired pipeline:
    data ingestion → idea generation → code generation → IC analysis →
    ranking → artifact storage.
    """
    task = mine_factors_task.delay(config.model_dump())
    return JobResponse(job_id=task.id, status="queued")


@router.get("/{job_id}", response_model=FactorMiningStatus)
async def get_factor_mining_status(job_id: str) -> FactorMiningStatus:
    """Query the progress and results of a factor mining job."""
    status = get_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Factor mining job '{job_id}' not found.")
    return status


# Strategy generation is logically related to factors + models;
# we mount it under /strategies via a secondary router.
router_strategies = APIRouter()


from app.models.schemas import GeneratedStrategy, StrategyGenerationConfig  # noqa: E402
from app.workers.strategy_generator import generate_strategy_task, get_result  # noqa: E402


@router_strategies.post("/generate", response_model=JobResponse)
async def submit_strategy_generation(config: StrategyGenerationConfig) -> JobResponse:
    """Generate a BaseStrategy-compatible Python module from a trained model.

    The generated strategy loads the model artifact at runtime and
    produces :class:`Signal` objects compatible with the core trading
    system.
    """
    task = generate_strategy_task.delay(config.model_dump())
    return JobResponse(job_id=task.id, status="queued")


@router_strategies.get("/{job_id}", response_model=GeneratedStrategy)
async def get_strategy_generation_result(job_id: str) -> GeneratedStrategy:
    """Retrieve the result of a strategy generation job."""
    result = get_result(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Strategy generation job '{job_id}' not found.")
    return result
