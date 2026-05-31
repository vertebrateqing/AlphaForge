"""Main API router for Auto-Research v1.

All endpoints are mounted under ``/research/v1``.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import experiments, factors, models

api_router = APIRouter()

api_router.include_router(factors.router, prefix="/factors", tags=["factors"])
api_router.include_router(models.router, prefix="/models", tags=["models"])
api_router.include_router(
    experiments.router, prefix="/experiments", tags=["experiments"]
)
api_router.include_router(
    factors.router_strategies, prefix="/strategies", tags=["strategies"]
)
