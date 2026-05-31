"""Pydantic schemas for the validation module."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ICReport(BaseModel):
    """IC analysis report for a factor."""

    factor_name: str
    method: str  # "pearson" or "spearman"
    ic_series: list[dict[str, object]]  # [{date: str, ic: float}]
    ic_mean: float
    ic_std: float
    icir: float
    positive_ratio: float
    t_stat: float
    p_value: float
    verdict: Literal["strong", "moderate", "weak", "invalid"]


class GroupStats(BaseModel):
    """Performance stats for a single quintile group."""

    group: int
    annualized_return: float
    sharpe_ratio: float
    max_drawdown: float
    nav_series: list[dict[str, object]]  # [{date: str, nav: float}]


class QuintileResult(BaseModel):
    """Result of quintile backtest."""

    factor_name: str
    n_groups: int
    groups: list[GroupStats]
    spread_return: float
    long_short_sharpe: float
    monotonicity_score: float
    verdict: Literal["strong", "moderate", "weak", "invalid"]


class BenchmarkReport(BaseModel):
    """Benchmark comparison report."""

    annualized_excess_return: float
    tracking_error: float
    information_ratio: float
    beta: float
    alpha: float
    excess_return_series: list[dict[str, object]]  # [{date, excess, cum_excess}]
    verdict: Literal["strong", "moderate", "weak", "invalid"]


class ValidationReport(BaseModel):
    """Full validation report combining IC, quintile, and benchmark results."""

    report_id: str
    factor_name: str | None
    experiment_id: str | None
    universe: list[str]
    start_date: str
    end_date: str
    forward_days: int
    ic_report: ICReport
    quintile_result: QuintileResult
    benchmark_report: BenchmarkReport
    overall_verdict: Literal["strong", "moderate", "weak", "invalid"]
    created_at: datetime


class ValidationRequest(BaseModel):
    """Request body for POST /validation/run."""

    factor_name: str | None = None
    experiment_id: str | None = None
    universe: list[str]
    start_date: str
    end_date: str
    forward_days: int = 5
