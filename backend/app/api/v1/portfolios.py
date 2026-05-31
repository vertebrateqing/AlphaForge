"""Portfolio CRUD endpoints."""

from typing import Any

from fastapi import APIRouter

from app.schemas.portfolio import PortfolioCreate, PortfolioOut, PortfolioUpdate

router = APIRouter()


@router.get("", response_model=list[PortfolioOut])
def list_portfolios() -> list[PortfolioOut]:
    """List all portfolios."""
    return []


@router.post("", response_model=PortfolioOut)
def create_portfolio(portfolio_in: PortfolioCreate) -> PortfolioOut:
    """Create a new portfolio."""
    # TODO: implement portfolio creation
    return PortfolioOut(id=1, created_at=None, **portfolio_in.model_dump())  # type: ignore[arg-type]


@router.get("/{portfolio_id}", response_model=PortfolioOut)
def get_portfolio(portfolio_id: int) -> PortfolioOut | None:
    """Get a portfolio by ID."""
    return None


@router.put("/{portfolio_id}", response_model=PortfolioOut)
def update_portfolio(portfolio_id: int, portfolio_in: PortfolioUpdate) -> PortfolioOut | None:
    """Update a portfolio."""
    return None


@router.delete("/{portfolio_id}")
def delete_portfolio(portfolio_id: int) -> dict[str, Any]:
    """Delete a portfolio."""
    return {"deleted": True}


@router.post("/{portfolio_id}/backtest")
def run_portfolio_backtest(portfolio_id: int) -> dict[str, Any]:
    """Run backtest for a portfolio."""
    return {"task_id": "placeholder"}
