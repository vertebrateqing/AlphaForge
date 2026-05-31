"""Base strategy interface for AlphaForge (shared contract).

This is a **copy** of ``backend/app/strategy/base.py`` maintained in the
Auto-Research service so that both services share the same interface
without cross-imports.  When the core interface changes, this file must
be kept in sync.

All trading strategies must inherit from :class:`BaseStrategy` and implement
the required abstract methods. This module also defines the :class:`Signal`
dataclass used for standardized communication between strategies and the
backtest / execution engines.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Optional


@dataclass(frozen=True)
class Signal:
    """A standardized trading signal produced by a strategy.

    Attributes:
        symbol: Stock symbol (e.g. ``"600519.SH"``).
        side: Direction of the trade — ``"buy"`` or ``"sell"``.
        weight: Portfolio weight allocation in the range ``[0.0, 1.0]``.
        reason: Human-readable explanation of why the signal was generated.
    """

    symbol: str
    side: Literal["buy", "sell"]
    weight: float
    reason: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.weight <= 1.0):
            raise ValueError(f"weight must be in [0, 1], got {self.weight}")
        if self.side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {self.side}")


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies.

    Subclasses must implement :attr:`name`, :meth:`on_bar`, and
    :meth:`get_params`.  Optional hooks :meth:`on_init` and
    :meth:`on_deinit` may be overridden for setup / teardown logic.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique human-readable strategy name."""
        ...

    @abstractmethod
    def on_bar(self, context: Any, bar: Any) -> Optional[Signal]:
        """Process a single bar and optionally emit a :class:`Signal`.

        Args:
            context: Strategy context object (portfolio state, history, etc.).
            bar: Current market bar (OHLCV + metadata).

        Returns:
            A :class:`Signal` if the strategy triggers, otherwise ``None``.
        """
        ...

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return the current strategy parameters as a dictionary.

        Returns:
            Dictionary mapping parameter names to values.
        """
        ...

    def set_params(self, params: dict[str, Any]) -> None:
        """Update strategy parameters at runtime.

        The default implementation updates attributes whose names match
        keys in *params*.  Subclasses may override this for custom
        validation or transformation.

        Args:
            params: Dictionary of parameter names to new values.

        Raises:
            ValueError: If a parameter key does not match any attribute.
        """
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")

    def on_init(self, context: Any) -> None:
        """Called once before the first bar.  Optional hook."""
        pass

    def on_deinit(self, context: Any) -> None:
        """Called once after the last bar.  Optional hook."""
        pass
