"""Unit tests for QuintileBacktester — TDD Red phase."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.validation.quintile_backtest import QuintileBacktester


def _make_monotone_data(
    n_dates: int = 60,
    n_stocks: int = 50,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Factor that strongly predicts: high score → high return."""
    np.random.seed(seed)
    dates = (
        pd.date_range("2023-01-01", periods=n_dates, freq="B")
        .strftime("%Y-%m-%d")
        .tolist()
    )
    cols = [f"S{i}" for i in range(n_stocks)]
    scores = pd.DataFrame(np.random.randn(n_dates, n_stocks), index=dates, columns=cols)
    # Returns = 0.5*score + noise (strong signal)
    returns_arr = 0.5 * scores.values + 0.5 * np.random.randn(n_dates, n_stocks)
    returns = pd.DataFrame(returns_arr / 100, index=dates, columns=cols)
    return scores, returns


def test_quintile_backtest_produces_5_groups() -> None:
    scores, returns = _make_monotone_data()
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns, n_groups=5)
    assert len(result.groups) == 5
    assert all(g.group in range(1, 6) for g in result.groups)


def test_quintile_top_group_beats_bottom() -> None:
    scores, returns = _make_monotone_data(n_stocks=100)
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns, n_groups=5)
    top = next(g for g in result.groups if g.group == 1)
    bottom = next(g for g in result.groups if g.group == 5)
    assert top.annualized_return > bottom.annualized_return


def test_quintile_nav_series_starts_at_one() -> None:
    scores, returns = _make_monotone_data()
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns)
    for g in result.groups:
        assert abs(g.nav_series[0]["nav"] - 1.0) < 1e-6


def test_spread_return_positive_for_good_factor() -> None:
    scores, returns = _make_monotone_data(n_stocks=100)
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns)
    assert result.spread_return > 0


def test_quintile_result_has_factor_name() -> None:
    scores, returns = _make_monotone_data()
    bt = QuintileBacktester()
    result = bt.run("my_factor", scores, returns)
    assert result.factor_name == "my_factor"


def test_quintile_monotonicity_score_positive_for_good_factor() -> None:
    scores, returns = _make_monotone_data(n_stocks=100, n_dates=120)
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns)
    # For a strongly predictive factor, monotonicity should be positive
    assert result.monotonicity_score > 0


def test_quintile_n_groups_3() -> None:
    scores, returns = _make_monotone_data()
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns, n_groups=3)
    assert len(result.groups) == 3
    assert result.n_groups == 3


def test_quintile_nav_series_all_have_date_and_nav() -> None:
    scores, returns = _make_monotone_data()
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns)
    for g in result.groups:
        for entry in g.nav_series:
            assert "date" in entry
            assert "nav" in entry


def test_quintile_long_short_sharpe_is_finite() -> None:
    scores, returns = _make_monotone_data(n_stocks=100)
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns)
    import math
    assert math.isfinite(result.long_short_sharpe)


def test_quintile_verdict_for_strong_factor() -> None:
    scores, returns = _make_monotone_data(n_stocks=100, n_dates=120, seed=0)
    bt = QuintileBacktester()
    result = bt.run("test_factor", scores, returns)
    assert result.verdict in ("strong", "moderate", "weak", "invalid")
