"""Experiment listing API endpoints.

Endpoints:
    GET /research/v1/experiments → List all experiments
"""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.models.schemas import ExperimentListResponse, ExperimentRecord

router = APIRouter()

# In-memory experiment store for demo purposes.
# In production this queries MongoDB ``research_experiments`` collection.
_experiments: list[ExperimentRecord] = []


@router.get("", response_model=ExperimentListResponse)
async def list_experiments(
    model_type: str | None = Query(None, description="Filter by model type."),
    tag: str | None = Query(None, description="Filter by tag."),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> ExperimentListResponse:
    """List all research experiments with optional filtering.

    Returns a paginated list of experiment summaries including status,
    model type, tags, and key metrics.
    """
    results = _experiments[:]
    if model_type:
        results = [e for e in results if e.model_type == model_type]
    if tag:
        results = [e for e in results if tag in e.tags]

    total = len(results)
    paginated = results[offset : offset + limit]
    return ExperimentListResponse(total=total, experiments=paginated)
