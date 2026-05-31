"""Unit tests for StockScorer — TDD Red phase."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.research.factor_store import FactorStore
from app.selection.scorer import FactorWeight, ScoreConfig, StockScorer


def _make_bars(n: int = 60, trend: float = 0.01, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    closes = 100 * np.cumprod(1 + np.random.randn(n) * 0.02 + trend)
    return pd.DataFrame(
        {
            "date": [f"2024-{i + 1:03d}" for i in range(n)],
            "open": closes,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.random.randint(int(1e6), int(1e7), n).astype(float),
            "amount": closes * np.random.randint(int(1e6), int(1e7), n),
        }
    )


def test_factor_scorer_returns_dict() -> None:
    np.random.seed(42)
    fs = FactorStore()
    scorer = StockScorer(factor_store=fs)
    bars = {"600519": _make_bars(), "000001": _make_bars(seed=1)}
    config = ScoreConfig(
        mode="factor",
        factor_weights=[FactorWeight(name="momentum_20d", weight=1.0)],
    )
    scores = scorer.score(["600519", "000001"], bars, config)
    assert set(scores.keys()) == {"600519", "000001"}
    assert all(isinstance(v, float) for v in scores.values())


def test_scorer_handles_missing_symbol() -> None:
    fs = FactorStore()
    scorer = StockScorer(factor_store=fs)
    scores = scorer.score(["MISSING"], {}, ScoreConfig())
    # Either returns 0.0 or omits the symbol — both are acceptable
    assert scores.get("MISSING", 0.0) == 0.0 or "MISSING" not in scores


def test_scorer_clips_to_range() -> None:
    np.random.seed(0)
    fs = FactorStore()
    scorer = StockScorer(factor_store=fs)
    bars = {f"SYM{i}": _make_bars(seed=i) for i in range(10)}
    scores = scorer.score(list(bars), bars, ScoreConfig())
    for v in scores.values():
        assert -3.1 <= v <= 3.1


def test_scorer_uses_all_factors_when_weights_empty() -> None:
    """When factor_weights is empty and mode=factor, use ALL built-in factors."""
    fs = FactorStore()
    scorer = StockScorer(factor_store=fs)
    bars = {f"SYM{i}": _make_bars(seed=i) for i in range(5)}
    config = ScoreConfig(mode="factor", factor_weights=[])
    scores = scorer.score(list(bars), bars, config)
    assert len(scores) == 5
    for v in scores.values():
        assert -3.1 <= v <= 3.1


def test_scorer_direction_affects_ranking() -> None:
    """direction=-1 should flip relative rankings compared to direction=+1."""
    np.random.seed(7)
    fs = FactorStore()
    bars = {f"SYM{i}": _make_bars(seed=i * 3) for i in range(6)}
    universe = list(bars)

    config_pos = ScoreConfig(
        mode="factor",
        factor_weights=[FactorWeight(name="momentum_20d", weight=1.0, direction=1)],
    )
    config_neg = ScoreConfig(
        mode="factor",
        factor_weights=[FactorWeight(name="momentum_20d", weight=1.0, direction=-1)],
    )
    scores_pos = scorer_for(fs).score(universe, bars, config_pos)
    scores_neg = scorer_for(fs).score(universe, bars, config_neg)

    # All scores should be negated (or at least reversed order)
    for sym in universe:
        assert abs(scores_pos[sym] + scores_neg[sym]) < 1e-9


def scorer_for(fs: FactorStore) -> StockScorer:
    return StockScorer(factor_store=fs)


def test_scorer_single_symbol_returns_zero() -> None:
    """With only one symbol, z-score is 0 (std=0), score clipped to 0."""
    fs = FactorStore()
    scorer = StockScorer(factor_store=fs)
    bars = {"600519": _make_bars()}
    config = ScoreConfig(
        mode="factor",
        factor_weights=[FactorWeight(name="momentum_20d", weight=1.0)],
    )
    scores = scorer.score(["600519"], bars, config)
    # With one symbol, z-score is 0/0=nan → treat as 0
    assert abs(scores.get("600519", 0.0)) < 1e-9
