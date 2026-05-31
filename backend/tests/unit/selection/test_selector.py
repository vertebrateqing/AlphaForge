"""Unit tests for StockSelector — TDD Red phase."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.research.factor_store import FactorStore
from app.selection.filter import FilterConfig, StockFilter
from app.selection.scorer import ScoreConfig, StockScorer
from app.selection.selector import SelectionConfig, StockSelector


def _make_bars(n: int = 60, seed: int = 0) -> pd.DataFrame:
    np.random.seed(seed)
    closes = 100 * np.cumprod(1 + np.random.randn(n) * 0.02)
    return pd.DataFrame(
        {
            "date": [
                f"2024-01-{i + 1:02d}" if i < 31 else f"2024-02-{i - 30:02d}"
                for i in range(n)
            ],
            "open": closes,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": 1e7 * np.ones(n),
            "amount": closes * 1e7,
        }
    )


@pytest.mark.asyncio
async def test_selector_returns_top_n() -> None:
    universe = [f"SYM{i:03d}" for i in range(20)]
    bars = {sym: _make_bars(seed=i) for i, sym in enumerate(universe)}
    selector = StockSelector(StockFilter(), StockScorer(FactorStore()))
    result = await selector.select(
        universe, bars, SelectionConfig(top_n=5), "2024-02-28"
    )
    assert len(result.selected) <= 5
    assert result.universe_size == 20


@pytest.mark.asyncio
async def test_selector_weights_sum_to_one() -> None:
    universe = [f"SYM{i:03d}" for i in range(10)]
    bars = {sym: _make_bars(seed=i) for i, sym in enumerate(universe)}
    selector = StockSelector(StockFilter(), StockScorer(FactorStore()))
    result = await selector.select(
        universe,
        bars,
        SelectionConfig(top_n=5, weight_scheme="equal"),
        "2024-02-28",
    )
    if result.selected:
        total = sum(s.weight for s in result.selected)
        assert abs(total - 1.0) < 1e-6


@pytest.mark.asyncio
async def test_selector_score_proportional_weights_sum_to_one() -> None:
    universe = [f"SYM{i:03d}" for i in range(10)]
    bars = {sym: _make_bars(seed=i) for i, sym in enumerate(universe)}
    selector = StockSelector(StockFilter(), StockScorer(FactorStore()))
    result = await selector.select(
        universe,
        bars,
        SelectionConfig(top_n=5, weight_scheme="score_proportional"),
        "2024-02-28",
    )
    if result.selected:
        total = sum(s.weight for s in result.selected)
        assert abs(total - 1.0) < 1e-6


@pytest.mark.asyncio
async def test_selector_empty_universe() -> None:
    selector = StockSelector(StockFilter(), StockScorer(FactorStore()))
    result = await selector.select(
        [], {}, SelectionConfig(top_n=5), "2024-02-28"
    )
    assert result.universe_size == 0
    assert result.filtered_size == 0
    assert result.selected == []


@pytest.mark.asyncio
async def test_selector_ranks_are_sequential() -> None:
    universe = [f"SYM{i:03d}" for i in range(10)]
    bars = {sym: _make_bars(seed=i) for i, sym in enumerate(universe)}
    selector = StockSelector(StockFilter(), StockScorer(FactorStore()))
    result = await selector.select(
        universe, bars, SelectionConfig(top_n=5), "2024-02-28"
    )
    if result.selected:
        ranks = [s.rank for s in result.selected]
        assert sorted(ranks) == list(range(1, len(ranks) + 1))


@pytest.mark.asyncio
async def test_selector_filtered_size_is_subset() -> None:
    universe = [f"SYM{i:03d}" for i in range(10)]
    bars = {sym: _make_bars(seed=i) for i, sym in enumerate(universe)}
    selector = StockSelector(StockFilter(), StockScorer(FactorStore()))
    result = await selector.select(
        universe, bars, SelectionConfig(top_n=5), "2024-02-28"
    )
    assert result.filtered_size <= result.universe_size
    assert len(result.selected) <= result.filtered_size
