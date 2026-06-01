"""Turnover-controlled stock selection via TopkDropout.

Replaces the "full portfolio reset each rebalance" approach with a
controlled-turnover strategy that limits the number of positions
dropped per rebalance cycle.  This matches QuantaAlpha's
TopkDropoutStrategy behaviour and reduces transaction costs.

Algorithm overview
------------------
At each rebalance date, given:
  - scores          : symbol → model score (higher = better)
  - current_holdings: symbols currently held
  - filtered_universe: symbols that pass hard filter (price, liquidity, …)

1. Rank filtered_universe by score descending → ranked_all.
2. top_topk  = set(ranked_all[:topk]).
3. mandatory_sell = {s for s in current_holdings if s not in filtered_universe}.
4. optional_candidates = {s for s in current_holdings if s not in top_topk} - mandatory_sell.
5. optional_sell = sort(optional_candidates, by score asc)[:n_drop].
6. to_sell = mandatory_sell | set(optional_sell).
7. current_after_sell = current_holdings - to_sell.
8. candidates_to_buy = [s for s in ranked_all if s not in current_after_sell].
9. n_buy = min(topk - len(current_after_sell), len(candidates_to_buy)).
10. to_buy = set(candidates_to_buy[:n_buy]).
11. new_holdings = list(current_after_sell | to_buy) capped at topk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class TopkDropoutConfig:
    """Configuration for TopkDropoutSelector."""

    topk: int = 10
    """Target portfolio size."""

    n_drop: int = 3
    """Maximum number of positions dropped (optional sells) per rebalance."""

    weight_scheme: Literal["equal", "score_proportional"] = "equal"
    """How to assign portfolio weights to holdings."""


class TopkDropoutSelector:
    """Turnover-controlled stock selector.

    Reduces transaction costs by limiting churn between rebalances:
    at most `n_drop` positions are optionally replaced per cycle.
    Stocks that fall out of the filtered universe (suspended/delisted)
    are always sold regardless of n_drop.
    """

    def __init__(self, config: TopkDropoutConfig) -> None:
        self.config = config

    def select(
        self,
        scores: dict[str, float],
        current_holdings: set[str],
        filtered_universe: list[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """Select new holdings with turnover control.

        Args:
            scores: symbol → model score (higher is better).
            current_holdings: Symbols currently held in the portfolio.
            filtered_universe: Symbols that pass all hard filters.

        Returns:
            (new_holdings, to_buy, to_sell)
            - new_holdings: final list of symbols to hold (len ≤ topk).
            - to_buy: symbols being bought this rebalance.
            - to_sell: symbols being sold this rebalance.
        """
        topk = self.config.topk
        n_drop = self.config.n_drop

        filtered_set = set(filtered_universe)

        # Step 1: Rank filtered_universe by score descending.
        # Symbols not in scores get a default score of 0.0.
        ranked: list[str] = sorted(
            filtered_universe,
            key=lambda s: scores.get(s, 0.0),
            reverse=True,
        )

        # Step 2: top-topk set.
        top_topk: set[str] = set(ranked[:topk])

        # Step 3: Mandatory sells — currently held but no longer in filtered universe.
        mandatory_sell: set[str] = {
            s for s in current_holdings if s not in filtered_set
        }

        # Step 4: Optional candidates — held but not in top-topk (and not mandatory sells).
        optional_candidates: set[str] = (
            {s for s in current_holdings if s not in top_topk} - mandatory_sell
        )

        # Step 5: Sort optional candidates by score ascending (worst first), take n_drop.
        optional_sorted = sorted(
            optional_candidates,
            key=lambda s: scores.get(s, 0.0),
        )
        optional_sell: list[str] = optional_sorted[:n_drop]

        # Step 6: Combined sells.
        to_sell_set: set[str] = mandatory_sell | set(optional_sell)

        # Step 7: Remaining holdings after selling.
        current_after_sell: set[str] = current_holdings - to_sell_set

        # Step 8-9: Best-ranked stocks not currently held (after sells).
        candidates_to_buy: list[str] = [
            s for s in ranked if s not in current_after_sell
        ]
        n_buy = min(topk - len(current_after_sell), len(candidates_to_buy))
        n_buy = max(n_buy, 0)

        # Step 10: Stocks to buy.
        to_buy_set: set[str] = set(candidates_to_buy[:n_buy])

        # Step 11: Final holdings, capped at topk.
        new_holdings_set = current_after_sell | to_buy_set
        # Order deterministically: by score descending.
        new_holdings: list[str] = sorted(
            new_holdings_set,
            key=lambda s: scores.get(s, 0.0),
            reverse=True,
        )[:topk]

        to_buy: list[str] = sorted(to_buy_set)
        to_sell: list[str] = sorted(to_sell_set)

        return new_holdings, to_buy, to_sell

    def assign_weights(
        self,
        holdings: list[str],
        scores: dict[str, float],
        config: TopkDropoutConfig,
    ) -> dict[str, float]:
        """Assign portfolio weights to holdings, summing to 1.0.

        Args:
            holdings: List of symbol names to weight.
            scores: symbol → model score used for proportional weighting.
            config: Configuration specifying the weighting scheme.

        Returns:
            dict mapping each symbol to its portfolio weight.
        """
        if not holdings:
            return {}

        if config.weight_scheme == "equal":
            w = 1.0 / len(holdings)
            return {s: w for s in holdings}

        # score_proportional: shift to all-positive, then normalise.
        raw_scores = [scores.get(s, 0.0) for s in holdings]
        min_score = min(raw_scores)
        # Shift so that all values are strictly positive (add |min| + small epsilon).
        shifted = [v - min_score + 1e-9 for v in raw_scores]
        total = sum(shifted)
        return {s: shifted[i] / total for i, s in enumerate(holdings)}
