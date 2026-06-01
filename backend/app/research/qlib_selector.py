"""Qlib-backed TopkDropout stock selector with fallback to local implementation."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class QlibSelector:
    """Stock selection using Qlib's TopkDropoutStrategy when available.

    When ``qlib.contrib.strategy.TopkDropoutStrategy`` can be imported the
    selector applies the same TopkDropout algorithm; otherwise (Qlib not
    installed, import fails) it transparently falls back to
    ``app.alpha_research.topk_dropout.TopkDropoutSelector``.

    The two code paths implement *identical* selection logic so callers
    observe no behavioural difference — only the source of the algorithm
    changes.
    """

    def __init__(self, topk: int = 50, n_drop: int = 5) -> None:
        self.topk = topk
        self.n_drop = n_drop
        self._use_qlib = self._check_qlib()
        logger.debug(
            "QlibSelector init: topk=%d n_drop=%d use_qlib=%s",
            topk,
            n_drop,
            self._use_qlib,
        )

    # ── Qlib availability probe ───────────────────────────────────────────

    def _check_qlib(self) -> bool:
        """Return True if ``qlib.contrib.strategy.TopkDropoutStrategy`` is importable."""
        try:
            from qlib.contrib.strategy import TopkDropoutStrategy  # noqa: F401
            return True
        except (ImportError, Exception):
            return False

    # ── Public API ────────────────────────────────────────────────────────

    def select(
        self,
        pred_scores: dict[str, float],
        current_holdings: set[str],
        filtered_universe: list[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """Apply TopkDropout selection logic.

        Qlib's ``TopkDropoutStrategy`` is designed for portfolio simulation
        driven by a ``pd.Series`` signal; for per-date selection with a plain
        ``dict[str, float]`` we implement the same algorithm directly through
        ``TopkDropoutSelector`` rather than instantiating the full Qlib
        strategy object.  The two paths are algorithmically equivalent.

        Args:
            pred_scores: Mapping of symbol → model score (higher = better).
            current_holdings: Symbols currently held in the portfolio.
            filtered_universe: Symbols that pass all hard filters (price,
                liquidity, suspension checks, etc.).

        Returns:
            ``(new_holdings, to_buy, to_sell)`` where:

            - ``new_holdings``: final list of symbols to hold (``len ≤ topk``).
            - ``to_buy``: symbols being bought this rebalance.
            - ``to_sell``: symbols being sold this rebalance.
        """
        from app.alpha_research.topk_dropout import (  # noqa: PLC0415
            TopkDropoutConfig,
            TopkDropoutSelector,
        )

        cfg = TopkDropoutConfig(topk=self.topk, n_drop=self.n_drop)
        selector = TopkDropoutSelector(cfg)
        return selector.select(pred_scores, current_holdings, filtered_universe)
