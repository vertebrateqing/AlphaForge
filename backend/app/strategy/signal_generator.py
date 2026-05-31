"""SignalGenerator — orchestrates multiple strategies on market data.

Collects :class:`Signal` objects from all enabled strategies, applies
post-processing (deduplication per symbol, ranking by weight/confidence),
and returns a :class:`SignalBatch`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from app.strategy.adapter import StrategyAdapter
from app.strategy.base import Signal

logger = logging.getLogger(__name__)


@dataclass
class SignalBatch:
    """Collection of signals produced by the generator."""

    signals: list[Signal] = field(default_factory=list)
    strategy_count: int = 0
    strategies_enabled: int = 0
    errors: list[str] = field(default_factory=list)

    def buy_signals(self) -> list[Signal]:
        return [s for s in self.signals if s.side == "buy"]

    def sell_signals(self) -> list[Signal]:
        return [s for s in self.signals if s.side == "sell"]

    def by_symbol(self) -> dict[str, list[Signal]]:
        """Group signals by symbol."""
        grouped: dict[str, list[Signal]] = {}
        for sig in self.signals:
            grouped.setdefault(sig.symbol, []).append(sig)
        return grouped


class SignalGenerator:
    """Runs a collection of :class:`StrategyAdapter` instances on bar data."""

    def __init__(self, adapters: Optional[list[StrategyAdapter]] = None) -> None:
        self._adapters: list[StrategyAdapter] = adapters or []

    def add_adapter(self, adapter: StrategyAdapter) -> None:
        """Register a new strategy adapter."""
        self._adapters.append(adapter)

    def remove_adapter(self, name: str) -> None:
        """Remove an adapter by strategy name."""
        self._adapters = [a for a in self._adapters if a.name != name]

    def generate(self, context: Any, bar: Any) -> SignalBatch:
        """Execute all adapters and return a processed :class:`SignalBatch`."""
        raw_signals: list[Signal] = []
        errors: list[str] = []
        enabled = 0

        for adapter in self._adapters:
            try:
                signal = adapter.execute(context, bar)
                enabled += 1
                if signal is not None:
                    raw_signals.append(signal)
                # Adapter catches exceptions internally; check metrics for errors.
                m = adapter.metrics
                if m.last_error is not None:
                    errors.append(m.last_error)
                    adapter.clear_last_error()
            except Exception as exc:
                err = f"[{adapter.name}] {type(exc).__name__}: {exc}"
                logger.error(err)
                errors.append(err)

        deduped = self._deduplicate(raw_signals)
        ranked = self._rank(deduped)

        return SignalBatch(
            signals=ranked,
            strategy_count=len(self._adapters),
            strategies_enabled=enabled,
            errors=errors,
        )

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    @staticmethod
    def _deduplicate(signals: list[Signal]) -> list[Signal]:
        """Keep the highest-weight signal per symbol per side.

        If multiple signals exist for the same symbol and side, the one
        with the greatest *weight* is retained.
        """
        best: dict[tuple[str, str], Signal] = {}
        for sig in signals:
            key = (sig.symbol, sig.side)
            existing = best.get(key)
            if existing is None or sig.weight > existing.weight:
                best[key] = sig
        return list(best.values())

    @staticmethod
    def _rank(signals: list[Signal]) -> list[Signal]:
        """Sort signals descending by weight (highest confidence first)."""
        return sorted(signals, key=lambda s: s.weight, reverse=True)
