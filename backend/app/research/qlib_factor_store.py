"""QlibFactorStore — Alpha158/360 factor computation via Qlib with pandas fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Factor name lists
# ---------------------------------------------------------------------------

# Alpha158 — 158 factors total
# KBAR (9): one-day bar shape descriptors
# PRICE (4): same-day normalised prices (CLOSE is implicit label, not a feature)
# ROLLING (29 types × 5 windows): each type over windows [5,10,20,30,60]
#   9 + 4 + 29*5 = 9 + 4 + 145 = 158  ✓

ALPHA158_FIELDS: list[str] = [
    # KBAR (9)
    "KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2",
    # PRICE (4)
    "OPEN0", "HIGH0", "LOW0", "VWAP0",
]

_ROLLING_FACTOR_NAMES = [
    "ROC", "MA", "STD", "BETA", "RSQR", "RESI",
    "MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV",
    "IMAX", "IMIN", "IMXD", "CORR", "CORD",
    "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD",
    "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD",
]
_WINDOWS = [5, 10, 20, 30, 60]

for _fname in _ROLLING_FACTOR_NAMES:
    for _w in _WINDOWS:
        ALPHA158_FIELDS.append(f"{_fname}{_w}")

# Alpha360 — 360 factors: 6 fields × 60 look-back days
# CLOSE0..59, OPEN0..59, HIGH0..59, LOW0..59, VWAP0..59, VOLUME0..59
ALPHA360_FIELDS: list[str] = []
for _f in ["CLOSE", "OPEN", "HIGH", "LOW", "VWAP", "VOLUME"]:
    for _d in range(60):
        ALPHA360_FIELDS.append(f"{_f}{_d}")


# ---------------------------------------------------------------------------
# QlibFactorStore
# ---------------------------------------------------------------------------


class QlibFactorStore:
    """Compute Alpha158/Alpha360 factors via Qlib DataHandler.

    Falls back gracefully when Qlib is not installed or the data directory
    has not been populated; in that case :py:attr:`is_ready` is ``False`` and
    all ``compute_*`` methods return an empty :class:`pandas.DataFrame`.

    LLM-generated factors can be registered at runtime via
    :py:meth:`register_llm_factor` and are included in
    :py:meth:`compute_combined`.
    """

    def __init__(
        self,
        qlib_dir: str = "~/.qlib/qlib_data/cn_data",
        fallback_factor_store: Any = None,
    ) -> None:
        self._qlib_dir: str = qlib_dir
        self._fallback: Any = fallback_factor_store
        self._qlib_ready: bool = False
        self._llm_factors: dict[str, Callable[..., Any]] = {}
        self._try_init_qlib()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _try_init_qlib(self) -> None:
        """Try to initialise Qlib.  Sets ``_qlib_ready = True`` on success."""
        try:
            import qlib  # type: ignore[import]
            from qlib.constant import REG_CN  # type: ignore[import]

            data_dir = Path(self._qlib_dir).expanduser()
            if (data_dir / "calendars" / "day.txt").exists():
                qlib.init(provider_uri=str(data_dir), region=REG_CN)
                self._qlib_ready = True
                logger.info("Qlib initialised from %s", data_dir)
            else:
                logger.warning(
                    "Qlib data directory not found at %s; using fallback factor store",
                    data_dir,
                )
        except ImportError:
            logger.warning(
                "pyqlib is not installed; QlibFactorStore will use fallback factor store. "
                "Install with: pip install pyqlib>=0.9.0,<1.0"
            )
        except Exception as exc:
            logger.warning(
                "Qlib init failed: %s — using fallback factor store", exc
            )

    # ------------------------------------------------------------------
    # Alpha158 / Alpha360
    # ------------------------------------------------------------------

    def compute_alpha158(
        self,
        instruments: list[str],
        start_time: str,
        end_time: str,
        fit_start_time: str | None = None,
        fit_end_time: str | None = None,
    ) -> pd.DataFrame:
        """Compute Alpha158 factors.

        Returns:
            DataFrame with MultiIndex ``(datetime, instrument)`` and 158 columns.
            Returns empty DataFrame when Qlib is not ready or computation fails.
        """
        if not self._qlib_ready:
            logger.warning("Qlib not ready; returning empty DataFrame for Alpha158")
            return pd.DataFrame()
        try:
            from qlib.contrib.data.handler import Alpha158  # type: ignore[import]

            handler = Alpha158(
                instruments=instruments,
                start_time=start_time,
                end_time=end_time,
                fit_start_time=fit_start_time or start_time,
                fit_end_time=fit_end_time or end_time,
            )
            return handler.fetch()
        except Exception as exc:
            logger.error("Alpha158 computation failed: %s", exc)
            return pd.DataFrame()

    def compute_alpha360(
        self,
        instruments: list[str],
        start_time: str,
        end_time: str,
    ) -> pd.DataFrame:
        """Compute Alpha360 factors.

        Returns:
            DataFrame with MultiIndex ``(datetime, instrument)`` and 360 columns.
            Returns empty DataFrame when Qlib is not ready or computation fails.
        """
        if not self._qlib_ready:
            logger.warning("Qlib not ready; returning empty DataFrame for Alpha360")
            return pd.DataFrame()
        try:
            from qlib.contrib.data.handler import Alpha360  # type: ignore[import]

            handler = Alpha360(
                instruments=instruments,
                start_time=start_time,
                end_time=end_time,
            )
            return handler.fetch()
        except Exception as exc:
            logger.error("Alpha360 computation failed: %s", exc)
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # LLM factor registration
    # ------------------------------------------------------------------

    def register_llm_factor(
        self,
        name: str,
        compute_fn: Callable[..., Any],
        description: str = "",
    ) -> None:
        """Register an LLM-generated factor for inclusion in :py:meth:`compute_combined`.

        Args:
            name:        Unique factor name (used as column header).
            compute_fn:  Callable ``(bars: pd.DataFrame) -> pd.Series``.
            description: Optional human-readable description (unused at runtime).
        """
        self._llm_factors[name] = compute_fn
        logger.info("Registered LLM factor: %s%s", name, f" — {description}" if description else "")

    # ------------------------------------------------------------------
    # Combined computation
    # ------------------------------------------------------------------

    def compute_combined(
        self,
        instruments: list[str],
        start_time: str,
        end_time: str,
        bars_dict: dict[str, pd.DataFrame] | None = None,
        factor_set: str = "alpha158",
        include_llm_factors: bool = True,
    ) -> pd.DataFrame:
        """Combine Qlib built-in factors with any registered LLM factors.

        When Qlib is not ready *and* ``bars_dict`` is provided, delegates to the
        fallback :class:`~app.research.factor_store.FactorStore` if one was
        supplied at construction time; otherwise returns an empty DataFrame.

        Args:
            instruments:        List of instrument codes.
            start_time:         Start date string (``YYYY-MM-DD``).
            end_time:           End date string (``YYYY-MM-DD``).
            bars_dict:          Optional symbol→OHLCV mapping used to compute
                                LLM factors (and as fallback input).
            factor_set:         ``"alpha158"`` or ``"alpha360"``.
            include_llm_factors: Whether to append registered LLM factors.

        Returns:
            Combined feature DataFrame, or empty DataFrame on failure.
        """
        # 1. Qlib built-in factors
        if factor_set == "alpha158":
            qlib_features = self.compute_alpha158(instruments, start_time, end_time)
        elif factor_set == "alpha360":
            qlib_features = self.compute_alpha360(instruments, start_time, end_time)
        else:
            logger.warning("Unknown factor_set '%s'; using alpha158", factor_set)
            qlib_features = self.compute_alpha158(instruments, start_time, end_time)

        # 2. LLM factors (computed per-symbol from bars_dict)
        llm_parts: list[pd.DataFrame] = []
        if include_llm_factors and self._llm_factors and bars_dict:
            for factor_name, fn in self._llm_factors.items():
                series_list: list[pd.Series] = []
                for sym, bars in bars_dict.items():
                    try:
                        result = fn(bars)
                        if isinstance(result, pd.Series):
                            # Ensure the series has a name for concat
                            result = result.rename(factor_name)
                            series_list.append(result)
                    except Exception as exc:
                        logger.warning("LLM factor '%s' failed for %s: %s", factor_name, sym, exc)
                if series_list:
                    try:
                        llm_parts.append(pd.concat(series_list, axis=0).to_frame(factor_name))
                    except Exception as exc:
                        logger.warning("Could not concat LLM factor '%s': %s", factor_name, exc)

        # 3. Merge
        if not qlib_features.empty and llm_parts:
            try:
                return pd.concat([qlib_features] + llm_parts, axis=1)
            except Exception as exc:
                logger.warning("Failed to concat LLM factors with Qlib features: %s", exc)
                return qlib_features

        if not qlib_features.empty:
            return qlib_features

        # 4. Fallback: use pandas FactorStore if provided
        if self._fallback is not None and bars_dict:
            try:
                logger.info("Using fallback FactorStore for factor computation")
                factor_names = [f["name"] for f in self._fallback.list_factors()]
                result_parts = []
                for sym, bars in bars_dict.items():
                    df = self._fallback.compute_batch(factor_names, bars)
                    df.index = pd.MultiIndex.from_tuples(
                        [(sym, i) for i in df.index], names=["instrument", "datetime"]
                    )
                    result_parts.append(df)
                if result_parts:
                    return pd.concat(result_parts, axis=0)
            except Exception as exc:
                logger.error("Fallback FactorStore failed: %s", exc)

        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def list_factors(self, factor_set: str = "alpha158") -> list[str]:
        """Return all factor names for the given factor set.

        Args:
            factor_set: ``"alpha158"``, ``"alpha360"``, or ``"combined"``
                        (returns Alpha158 + registered LLM factors).

        Returns:
            List of factor name strings.
        """
        if factor_set == "alpha158":
            return list(ALPHA158_FIELDS)
        if factor_set == "alpha360":
            return list(ALPHA360_FIELDS)
        # "combined" or any other value → Alpha158 + LLM factors
        return list(ALPHA158_FIELDS) + list(self._llm_factors.keys())

    @property
    def is_ready(self) -> bool:
        """``True`` if Qlib was successfully initialised."""
        return self._qlib_ready
