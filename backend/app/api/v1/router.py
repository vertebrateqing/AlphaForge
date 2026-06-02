"""Aggregate v1 API router."""

from fastapi import APIRouter

from app.api.v1 import auth, market, portfolios, trading

api_router = APIRouter()

api_router.include_router(auth.router,       prefix="/auth",       tags=["auth"])
api_router.include_router(market.router,     prefix="/market",     tags=["market"])
api_router.include_router(portfolios.router, prefix="/portfolios", tags=["portfolios"])
api_router.include_router(trading.router,    prefix="/trading",    tags=["trading"])
