"""StockSelector: orchestrates filter → score → top-N → weight assignment."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.selection import (
    SelectionConfig,
    SelectionResult,
    StockRank,
)
from app.selection.filter import StockFilter
from app.selection.scorer import StockScorer

logger = logging.getLogger(__name__)


class StockSelector:
    """Orchestrate the full selection pipeline."""

    def __init__(
        self,
        filter_: StockFilter,
        scorer: StockScorer,
    ) -> None:
        self._filter = filter_
        self._scorer = scorer

    async def select(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
        config: SelectionConfig,
        as_of_date: str,
        instrument_meta: dict[str, dict[str, Any]] | None = None,
    ) -> SelectionResult:
        """Full pipeline: filter → score → top-N → assign weights.

        Args:
            universe: Candidate stock symbols.
            bars: OHLCV data keyed by symbol.
            config: Combined filter + score + top-N config.
            as_of_date: Selection date (YYYY-MM-DD).
            instrument_meta: Optional instrument metadata.

        Returns:
            SelectionResult with ranked stocks and weights.
        """
        universe_size = len(universe)

        if not universe:
            return SelectionResult(
                as_of_date=as_of_date,
                universe_size=0,
                filtered_size=0,
                selected=[],
            )

        # Step 1: Hard filter
        filtered = self._filter.filter(
            universe, bars, config.filter_config, instrument_meta
        )
        filtered_size = len(filtered)

        if not filtered:
            return SelectionResult(
                as_of_date=as_of_date,
                universe_size=universe_size,
                filtered_size=0,
                selected=[],
            )

        # Step 2: Score remaining stocks
        scores = self._scorer.score(filtered, bars, config.score_config)

        # Step 3: Sort by score descending, take top-N
        top_n = min(config.top_n, filtered_size)
        sorted_syms = sorted(scores.keys(), key=lambda s: scores.get(s, 0.0), reverse=True)
        top_syms = sorted_syms[:top_n]

        # Step 4: Assign weights
        weights = self._assign_weights(top_syms, scores, config)

        selected = [
            StockRank(
                symbol=sym,
                rank=rank,
                score=float(scores.get(sym, 0.0)),
                weight=float(weights.get(sym, 0.0)),
            )
            for rank, sym in enumerate(top_syms, start=1)
        ]

        return SelectionResult(
            as_of_date=as_of_date,
            universe_size=universe_size,
            filtered_size=filtered_size,
            selected=selected,
        )

    def _assign_weights(
        self,
        top_syms: list[str],
        scores: dict[str, float],
        config: SelectionConfig,
    ) -> dict[str, float]:
        """Compute portfolio weight for each selected symbol."""
        if not top_syms:
            return {}

        n = len(top_syms)

        if config.weight_scheme == "equal":
            w = 1.0 / n
            return {sym: w for sym in top_syms}

        # score_proportional: shift to all-positive then normalise
        raw = np.array([scores.get(s, 0.0) for s in top_syms], dtype=float)
        shifted = raw - raw.min() + 1e-9  # all positive
        total = float(shifted.sum())
        if total < 1e-12:
            return {sym: 1.0 / n for sym in top_syms}
        return {sym: float(shifted[i] / total) for i, sym in enumerate(top_syms)}
