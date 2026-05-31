"""Factor idea templates and LLM prompt stubs.

This module provides a seed library of factor ideas inspired by
classical quantitative finance and RD-Agent's automated factor mining
pipeline.  Ideas are categorized by domain and can be expanded via
LLM-based generation (Phase 9).

References:
    - RD-Agent (Microsoft, NeurIPS 2025): https://github.com/microsoft/RD-Agent
    - Alpha158 / Alpha360 factor definitions (Qlib)
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class FactorIdea:
    """A single factor idea with metadata."""

    name: str
    category: str
    description: str
    formula_stub: str
    expected_ic: float = 0.02


# ------------------------------------------------------------------
# Seed factor idea library
# ------------------------------------------------------------------

PRICE_VOLUME_IDEAS: list[FactorIdea] = [
    FactorIdea(
        name="momentum_20d",
        category="price_volume",
        description="20-day price momentum (return over 20 bars).",
        formula_stub="(close_t / close_t-20) - 1",
        expected_ic=0.03,
    ),
    FactorIdea(
        name="momentum_60d",
        category="price_volume",
        description="60-day price momentum (medium-term trend).",
        formula_stub="(close_t / close_t-60) - 1",
        expected_ic=0.025,
    ),
    FactorIdea(
        name="rsi_14",
        category="price_volume",
        description="14-day Relative Strength Index (mean-reversion signal).",
        formula_stub="rsi(close, 14)",
        expected_ic=0.02,
    ),
    FactorIdea(
        name="macd_signal",
        category="price_volume",
        description="MACD signal line crossovers.",
        formula_stub="ema(close,12) - ema(close,26) - ema(macd,9)",
        expected_ic=0.015,
    ),
    FactorIdea(
        name="volume_ratio_20d",
        category="price_volume",
        description="Current volume vs 20-day average (volume anomaly).",
        formula_stub="volume_t / mean(volume, 20)",
        expected_ic=0.035,
    ),
    FactorIdea(
        name="volatility_20d",
        category="price_volume",
        description="20-day realized volatility (std of daily returns).",
        formula_stub="std(returns, 20)",
        expected_ic=0.02,
    ),
    FactorIdea(
        name="bb_position",
        category="price_volume",
        description="Position within Bollinger Bands (-1 to +1).",
        formula_stub="(close - sma(close,20)) / (2 * std(close,20))",
        expected_ic=0.018,
    ),
]

MICROSTRUCTURE_IDEAS: list[FactorIdea] = [
    FactorIdea(
        name="turnover_20d",
        category="microstructure",
        description="20-day average turnover rate (liquidity proxy).",
        formula_stub="mean(turnover, 20)",
        expected_ic=0.04,
    ),
    FactorIdea(
        name="amplitude_20d",
        category="microstructure",
        description="20-day average (high-low)/close (intraday volatility).",
        formula_stub="mean((high - low) / close, 20)",
        expected_ic=0.03,
    ),
    FactorIdea(
        name="price_impact",
        category="microstructure",
        description="Return per unit of volume (price impact proxy).",
        formula_stub="returns / volume",
        expected_ic=0.025,
    ),
]

FINANCIAL_IDEAS: list[FactorIdea] = [
    FactorIdea(
        name="roe_ttm",
        category="financial",
        description="Return on Equity (trailing twelve months).",
        formula_stub="net_income_ttm / equity",
        expected_ic=0.015,
    ),
    FactorIdea(
        name="pe_ratio",
        category="financial",
        description="Price-to-Earnings ratio (value factor).",
        formula_stub="market_cap / net_income_ttm",
        expected_ic=0.01,
    ),
    FactorIdea(
        name="revenue_growth_yoy",
        category="financial",
        description="Year-over-year revenue growth.",
        formula_stub="(revenue_ttm / revenue_ttm_1y) - 1",
        expected_ic=0.02,
    ),
]

ALL_IDEAS: list[FactorIdea] = (
    PRICE_VOLUME_IDEAS + MICROSTRUCTURE_IDEAS + FINANCIAL_IDEAS
)


# ------------------------------------------------------------------
# Idea generation functions
# ------------------------------------------------------------------

def list_ideas(category: str | None = None) -> list[FactorIdea]:
    """Return all factor ideas, optionally filtered by category."""
    if category is None:
        return ALL_IDEAS[:]
    return [idea for idea in ALL_IDEAS if idea.category == category]


def generate_ideas(
    categories: list[str] | None = None,
    max_ideas: int = 50,
    use_llm: bool = False,
) -> list[FactorIdea]:
    """Generate a pool of factor ideas.

    Args:
        categories: Factor categories to include.  If None, all categories.
        max_ideas: Maximum number of ideas to return.
        use_llm: Whether to invoke an LLM for novel idea generation.
            (Stub: logs intent and falls back to template-based generation.)

    Returns:
        List of :class:`FactorIdea` objects.
    """
    if use_llm:
        logger.info("LLM idea generation requested (stub: not implemented).")

    candidates: list[FactorIdea] = []
    cats = categories or ["price_volume", "microstructure", "financial"]
    for cat in cats:
        candidates.extend(list_ideas(cat))

    # Shuffle and cap
    random.shuffle(candidates)
    selected = candidates[:max_ideas]
    logger.info(
        "Generated %d factor ideas from categories %s", len(selected), cats
    )
    return selected


def build_llm_prompt(universe: list[str], start_date: str, end_date: str) -> str:
    """Build a prompt for LLM-based factor idea generation.

    This is a **stub** prompt template.  In production, the prompt would
    be sent to an LLM API (OpenAI, Azure, local model) and the response
    parsed into :class:`FactorIdea` objects.
    """
    prompt = f"""You are a quantitative research assistant specializing in A-share factor mining.

Task: Generate novel quantitative factors for the Chinese A-share market.

Universe: {universe if universe else "CSI300 constituents"}
Date Range: {start_date} to {end_date}

Requirements:
1. Each factor must be computable from OHLCV, volume, turnover, and fundamental data.
2. Factors should be economically motivated (not purely data-mined).
3. Provide a Python formula stub using pandas/numpy.
4. Estimate the expected Information Coefficient (IC) based on A-share research.

Output format (JSON array):
[
  {{
    "name": "factor_name",
    "category": "price_volume|microstructure|financial",
    "description": "...",
    "formula_stub": "...",
    "expected_ic": 0.03
  }}
]
"""
    return prompt
