"""Aggregate v1 API router."""

from fastapi import APIRouter

from app.api.v1 import (
    alpha_research, auth, backtests, market, portfolios,
    research, selection, strategies, trading, validation,
)

api_router = APIRouter()

api_router.include_router(auth.router,           prefix="/auth",           tags=["auth"])
api_router.include_router(market.router,         prefix="/market",         tags=["market"])
api_router.include_router(strategies.router,     prefix="/strategies",     tags=["strategies"])
api_router.include_router(portfolios.router,     prefix="/portfolios",     tags=["portfolios"])
api_router.include_router(backtests.router,      prefix="/backtests",      tags=["backtests"])
api_router.include_router(research.router,       prefix="/research",       tags=["research"])
api_router.include_router(trading.router,        prefix="/trading",        tags=["trading"])
api_router.include_router(selection.router,      prefix="/selection",      tags=["selection"])
api_router.include_router(validation.router,     prefix="/validation",     tags=["validation"])
api_router.include_router(alpha_research.router, prefix="/alpha-research", tags=["alpha-research"])
