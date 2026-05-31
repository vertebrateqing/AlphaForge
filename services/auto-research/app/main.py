"""FastAPI application for the Auto-Research microservice.

This service is deployed independently from the core AlphaForge trading
system.  It provides endpoints for factor mining, model training,
strategy code generation, and experiment tracking.

Shared contracts:
    - ``app/shared/base.py`` contains :class:`BaseStrategy` and
      :class:`Signal` copied from the core backend.  Both services must
      keep this file in sync.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.config import settings

app = FastAPI(
    title="AlphaForge Auto-Research",
    description="Automated factor mining, model training, and strategy generation for A-share quant.",
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.api_prefix)


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    """Service health check endpoint."""
    return {"status": "ok", "service": settings.app_name}
