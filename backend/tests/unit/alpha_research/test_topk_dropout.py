"""Unit tests for app/alpha_research/topk_dropout.py.

Tests are written before implementation (TDD: Red → Green → Refactor).
"""

from __future__ import annotations

import pytest

from app.alpha_research.topk_dropout import TopkDropoutConfig, TopkDropoutSelector


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def make_selector(topk: int = 3, n_drop: int = 1) -> TopkDropoutSelector:
    return TopkDropoutSelector(TopkDropoutConfig(topk=topk, n_drop=n_drop))


# ──────────────────────────────────────────────────────────────────────────────
# Basic selection logic
# ──────────────────────────────────────────────────────────────────────────────


class TestTopkDropoutSelectorBasic:
    def test_no_holdings_buys_top_k(self) -> None:
        """With no current holdings, buy the top-k stocks."""
        scores = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6, "E": 0.5}
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, set(), list(scores.keys()))
        assert set(new_h) == {"A", "B", "C"}
        assert set(to_buy) == {"A", "B", "C"}
        assert to_sell == []

    def test_full_holdings_all_in_top_k_no_trades(self) -> None:
        """If all current holdings are in top-k, no trades should happen."""
        scores = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6, "E": 0.5}
        current = {"A", "B", "C"}
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, current, list(scores.keys()))
        assert set(new_h) == {"A", "B", "C"}
        assert to_buy == []
        assert to_sell == []

    def test_two_stocks_fall_out_n_drop_one(self) -> None:
        """D and E are below top-3 but n_drop=1 so only worst is dropped."""
        # Scores: A=0.9, B=0.8, C=0.7, D=0.6, E=0.5
        # Current: {A, D, E}  top-3={A,B,C}
        # D and E are optional sell candidates. Sort by score asc: [E(0.5), D(0.6)]
        # n_drop=1 → sell only E (worst)
        scores = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6, "E": 0.5}
        current = {"A", "D", "E"}
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, current, list(scores.keys()))
        assert "E" in to_sell
        assert "D" not in to_sell
        assert len(to_sell) == 1
        assert len(new_h) <= 3

    def test_mandatory_sell_suspended_stock(self) -> None:
        """Suspended stock (not in filtered_universe) must be sold regardless of n_drop."""
        scores = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6}
        current = {"A", "B", "X"}   # X is not in scores/universe → suspended
        filtered = ["A", "B", "C", "D"]
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, current, filtered)
        assert "X" in to_sell

    def test_mandatory_sell_fills_slot(self) -> None:
        """After mandatory sell, a new stock is bought to fill the slot."""
        scores = {"A": 0.9, "B": 0.8, "C": 0.7}
        current = {"A", "B", "SUSP"}  # SUSP not in universe
        filtered = ["A", "B", "C"]
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, current, filtered)
        assert "SUSP" in to_sell
        assert "C" in to_buy
        assert set(new_h) == {"A", "B", "C"}

    def test_holdings_never_exceed_topk(self) -> None:
        """Final holdings count must never exceed topk."""
        scores = {f"S{i}": float(10 - i) for i in range(10)}
        current = {f"S{i}" for i in range(5)}
        filtered = list(scores.keys())
        sel = make_selector(topk=3, n_drop=2)
        new_h, _, _ = sel.select(scores, current, filtered)
        assert len(new_h) <= 3

    def test_spec_example(self) -> None:
        """Exact example from SPEC section 5.3."""
        scores = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6, "E": 0.5}
        current = {"A", "B", "D"}
        filtered = list(scores.keys())
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, current, filtered)
        assert set(new_h) == {"A", "B", "C"}
        assert set(to_buy) == {"C"}
        assert set(to_sell) == {"D"}

    def test_empty_universe(self) -> None:
        """Empty filtered universe returns empty holdings."""
        scores: dict[str, float] = {}
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, set(), [])
        assert new_h == []
        assert to_buy == []
        assert to_sell == []

    def test_empty_scores_graceful(self) -> None:
        """If scores is empty but current holdings are held, they become mandatory sells
        since they are not in filtered_universe."""
        scores: dict[str, float] = {}
        current = {"A", "B"}
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, current, [])
        assert set(to_sell) == {"A", "B"}
        assert new_h == []

    def test_partial_holdings_below_topk(self) -> None:
        """If we hold fewer than topk stocks, buy up to topk."""
        scores = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6, "E": 0.5}
        current = {"A"}  # only 1 held, topk=3
        filtered = list(scores.keys())
        sel = make_selector(topk=3, n_drop=1)
        new_h, to_buy, to_sell = sel.select(scores, current, filtered)
        assert len(new_h) == 3
        assert "A" in new_h
        # Should buy 2 more
        assert len(to_buy) == 2

    def test_n_drop_zero_no_optional_sells(self) -> None:
        """n_drop=0 means no optional sells; only mandatory sells allowed."""
        scores = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6}
        current = {"A", "B", "D"}   # D ranked 4th (outside top-3), but n_drop=0
        filtered = list(scores.keys())
        sel = make_selector(topk=3, n_drop=0)
        new_h, to_buy, to_sell = sel.select(scores, current, filtered)
        # D should NOT be sold (n_drop=0), no mandatory sells
        assert "D" not in to_sell
        assert to_sell == []

    def test_to_sell_is_subset_of_current_holdings(self) -> None:
        scores = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6}
        current = {"A", "B"}
        filtered = list(scores.keys())
        sel = make_selector(topk=3, n_drop=1)
        _, _, to_sell = sel.select(scores, current, filtered)
        assert all(s in current for s in to_sell)

    def test_to_buy_not_in_original_holdings(self) -> None:
        scores = {"A": 0.9, "B": 0.8, "C": 0.7}
        current = {"A"}
        filtered = list(scores.keys())
        sel = make_selector(topk=3, n_drop=1)
        _, to_buy, _ = sel.select(scores, current, filtered)
        for s in to_buy:
            assert s not in current


# ──────────────────────────────────────────────────────────────────────────────
# Weight assignment
# ──────────────────────────────────────────────────────────────────────────────


class TestWeightAssignment:
    def test_equal_weights_sum_to_one(self) -> None:
        scores = {"A": 0.9, "B": 0.8, "C": 0.7}
        cfg = TopkDropoutConfig(topk=3, n_drop=1, weight_scheme="equal")
        sel = TopkDropoutSelector(cfg)
        weights = sel.assign_weights(["A", "B", "C"], scores, cfg)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)

    def test_equal_weights_all_equal(self) -> None:
        scores = {"A": 0.9, "B": 0.8, "C": 0.7}
        cfg = TopkDropoutConfig(topk=3, n_drop=1, weight_scheme="equal")
        sel = TopkDropoutSelector(cfg)
        weights = sel.assign_weights(["A", "B", "C"], scores, cfg)
        values = list(weights.values())
        assert all(abs(v - values[0]) < 1e-9 for v in values)

    def test_score_proportional_weights_sum_to_one(self) -> None:
        scores = {"A": 0.9, "B": 0.8, "C": 0.7}
        cfg = TopkDropoutConfig(topk=3, n_drop=1, weight_scheme="score_proportional")
        sel = TopkDropoutSelector(cfg)
        weights = sel.assign_weights(["A", "B", "C"], scores, cfg)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)

    def test_score_proportional_higher_score_higher_weight(self) -> None:
        scores = {"A": 0.9, "B": 0.8, "C": 0.7}
        cfg = TopkDropoutConfig(topk=3, n_drop=1, weight_scheme="score_proportional")
        sel = TopkDropoutSelector(cfg)
        weights = sel.assign_weights(["A", "B", "C"], scores, cfg)
        assert weights["A"] > weights["B"] > weights["C"]

    def test_score_proportional_negative_scores(self) -> None:
        """Negative scores should still produce positive weights summing to 1."""
        scores = {"A": -0.1, "B": -0.5, "C": -0.3}
        cfg = TopkDropoutConfig(topk=3, n_drop=1, weight_scheme="score_proportional")
        sel = TopkDropoutSelector(cfg)
        weights = sel.assign_weights(["A", "B", "C"], scores, cfg)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
        assert all(v >= 0 for v in weights.values())

    def test_single_holding_weight_is_one(self) -> None:
        scores = {"A": 0.9}
        cfg = TopkDropoutConfig(topk=1, n_drop=0, weight_scheme="equal")
        sel = TopkDropoutSelector(cfg)
        weights = sel.assign_weights(["A"], scores, cfg)
        assert weights["A"] == pytest.approx(1.0)

    def test_weights_cover_all_holdings(self) -> None:
        holdings = ["A", "B", "C"]
        scores = {"A": 0.9, "B": 0.8, "C": 0.7}
        cfg = TopkDropoutConfig(topk=3, n_drop=1, weight_scheme="equal")
        sel = TopkDropoutSelector(cfg)
        weights = sel.assign_weights(holdings, scores, cfg)
        assert set(weights.keys()) == set(holdings)


# ──────────────────────────────────────────────────────────────────────────────
# TopkDropoutConfig defaults
# ──────────────────────────────────────────────────────────────────────────────


class TestTopkDropoutConfig:
    def test_default_values(self) -> None:
        cfg = TopkDropoutConfig()
        assert cfg.topk == 10
        assert cfg.n_drop == 3
        assert cfg.weight_scheme == "equal"

    def test_custom_values(self) -> None:
        cfg = TopkDropoutConfig(topk=5, n_drop=2, weight_scheme="score_proportional")
        assert cfg.topk == 5
        assert cfg.n_drop == 2
        assert cfg.weight_scheme == "score_proportional"
