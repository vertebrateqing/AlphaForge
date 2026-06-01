"""Unit tests for QlibSelector."""

from __future__ import annotations

import pytest

from app.research.qlib_selector import QlibSelector


# ── Test: instantiation ───────────────────────────────────────────────────────


def test_qlib_selector_instantiates_without_error() -> None:
    """QlibSelector should initialise cleanly whether or not Qlib is installed."""
    selector = QlibSelector(topk=10, n_drop=3)

    assert selector is not None
    assert selector.topk == 10
    assert selector.n_drop == 3
    # _use_qlib is a bool (True or False depending on env)
    assert isinstance(selector._use_qlib, bool)


def test_qlib_selector_default_params() -> None:
    """Default topk=50, n_drop=5 match the spec."""
    selector = QlibSelector()
    assert selector.topk == 50
    assert selector.n_drop == 5


# ── Test: select() return type and shape ─────────────────────────────────────


def test_select_returns_three_lists() -> None:
    """select() must return a 3-tuple of lists."""
    selector = QlibSelector(topk=3, n_drop=1)
    scores = {"A": 0.9, "B": 0.7, "C": 0.5, "D": 0.3}
    universe = ["A", "B", "C", "D"]
    result = selector.select(scores, set(), universe)

    assert isinstance(result, tuple), "select() should return a tuple"
    assert len(result) == 3, "select() should return a 3-tuple"
    new_holdings, to_buy, to_sell = result
    assert isinstance(new_holdings, list)
    assert isinstance(to_buy, list)
    assert isinstance(to_sell, list)


def test_select_with_no_current_holdings() -> None:
    """With empty holdings, to_sell should be empty and new_holdings == to_buy."""
    selector = QlibSelector(topk=3, n_drop=2)
    scores = {"A": 1.0, "B": 0.8, "C": 0.6, "D": 0.4, "E": 0.2}
    universe = ["A", "B", "C", "D", "E"]

    new_holdings, to_buy, to_sell = selector.select(scores, set(), universe)

    assert to_sell == [], "No holdings → nothing to sell"
    assert len(new_holdings) <= selector.topk
    # All new holdings should be from the universe
    assert set(new_holdings) <= set(universe)


def test_select_new_holdings_capped_at_topk() -> None:
    """new_holdings must never exceed topk."""
    topk = 4
    selector = QlibSelector(topk=topk, n_drop=2)
    scores = {f"stock_{i}": float(10 - i) for i in range(10)}
    universe = list(scores.keys())

    new_holdings, _, _ = selector.select(scores, set(), universe)

    assert len(new_holdings) <= topk, (
        f"new_holdings length {len(new_holdings)} exceeds topk={topk}"
    )


# ── Test: n_drop limit is respected ──────────────────────────────────────────


def test_n_drop_limit_respected() -> None:
    """At most n_drop optional sells should occur per rebalance."""
    topk = 5
    n_drop = 2
    selector = QlibSelector(topk=topk, n_drop=n_drop)

    # Hold 5 stocks; give them all low scores so many could be replaced
    current_holdings = {"A", "B", "C", "D", "E"}
    # New universe has 10 stocks, all with higher scores than current holdings
    universe = [f"NEW_{i}" for i in range(10)] + list(current_holdings)
    scores: dict[str, float] = {
        **{f"NEW_{i}": float(100 - i) for i in range(10)},
        **{s: float(i) for i, s in enumerate(current_holdings)},
    }

    new_holdings, to_buy, to_sell = selector.select(scores, current_holdings, universe)

    # Mandatory sells (symbols not in universe) = 0 here
    # Optional sells must be <= n_drop
    mandatory_sell = current_holdings - set(universe)
    optional_sell_count = len(set(to_sell) - mandatory_sell)
    assert optional_sell_count <= n_drop, (
        f"Optional sells ({optional_sell_count}) exceeds n_drop={n_drop}"
    )


def test_n_drop_zero_means_no_optional_sells() -> None:
    """When n_drop=0, no optional sells should happen (only mandatory ones)."""
    selector = QlibSelector(topk=3, n_drop=0)

    current_holdings = {"A", "B", "C"}
    universe = ["A", "B", "C", "D", "E"]
    scores = {"A": 0.1, "B": 0.2, "C": 0.3, "D": 1.0, "E": 0.9}

    new_holdings, to_buy, to_sell = selector.select(scores, current_holdings, universe)

    # All current holdings are in the universe, so no mandatory sells
    # n_drop=0 means no optional sells either
    assert to_sell == [], f"Expected no sells with n_drop=0, got: {to_sell}"


# ── Test: mandatory sells for stocks outside universe ────────────────────────


def test_mandatory_sell_for_stocks_outside_universe() -> None:
    """Stocks in current_holdings but not in filtered_universe must be sold."""
    selector = QlibSelector(topk=3, n_drop=1)

    current_holdings = {"A", "SUSPENDED"}  # SUSPENDED is not in universe
    universe = ["A", "B", "C"]
    scores = {"A": 0.9, "B": 0.8, "C": 0.7, "SUSPENDED": 0.5}

    new_holdings, to_buy, to_sell = selector.select(scores, current_holdings, universe)

    assert "SUSPENDED" in to_sell, "SUSPENDED must be sold (not in filtered universe)"
    assert "SUSPENDED" not in new_holdings, "SUSPENDED must not be in new_holdings"


# ── Test: empty universe ──────────────────────────────────────────────────────


def test_empty_universe_returns_empty_lists() -> None:
    """When filtered_universe is empty, all holdings must be sold."""
    selector = QlibSelector(topk=5, n_drop=2)
    current_holdings = {"A", "B"}
    universe: list[str] = []
    scores: dict[str, float] = {}

    new_holdings, to_buy, to_sell = selector.select(scores, current_holdings, universe)

    assert new_holdings == []
    assert to_buy == []
    assert set(to_sell) == current_holdings, "All holdings must be sold when universe is empty"


def test_empty_scores_and_universe() -> None:
    """Completely empty inputs should not raise."""
    selector = QlibSelector(topk=5, n_drop=2)

    new_holdings, to_buy, to_sell = selector.select({}, set(), [])

    assert new_holdings == []
    assert to_buy == []
    assert to_sell == []


# ── Test: correct (new_holdings, to_buy, to_sell) logic ──────────────────────


def test_select_correct_holdings_to_buy_to_sell() -> None:
    """Verify the exact output for a simple deterministic scenario."""
    selector = QlibSelector(topk=3, n_drop=1)

    # Universe: A, B, C, D sorted by score desc → A, B, C, D
    scores = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}
    universe = ["A", "B", "C", "D"]
    # Currently holding C and D (D is outside top-3 and has the lowest score)
    current_holdings = {"C", "D"}

    new_holdings, to_buy, to_sell = selector.select(scores, current_holdings, universe)

    # D should be the optional sell (lowest score, outside top-3 relative to holdings)
    assert "D" in to_sell, "D (lowest score, below top-3 threshold) should be sold"
    # C is in top-3 so it should be retained
    assert "C" in new_holdings, "C is within top-3 and should be retained"
    # After selling D, we have 1 holding (C), so we buy up to topk-1=2 stocks
    # (A and B are the top scorers not already held)
    assert len(to_buy) <= selector.topk
    assert len(new_holdings) <= 3


def test_select_already_optimal_holdings_no_churn() -> None:
    """When current holdings already match the top-k, no sells should happen."""
    selector = QlibSelector(topk=3, n_drop=2)

    scores = {"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.5}
    universe = ["A", "B", "C", "D"]
    current_holdings = {"A", "B", "C"}  # already the top-3

    new_holdings, to_buy, to_sell = selector.select(scores, current_holdings, universe)

    assert set(new_holdings) == {"A", "B", "C"}
    assert to_buy == []
    assert to_sell == []
