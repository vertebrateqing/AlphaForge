"""QlibFactorStore — pure Qlib Alpha158/Alpha360 factor computation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Factor name lists
# ---------------------------------------------------------------------------

# Alpha158 factor names — 158 total
# KBAR (9): one-day bar shape descriptors
# PRICE (4): same-day normalised prices (CLOSE is implicit label, not a feature)
# ROLLING (29 types × 5 windows): each type over windows [5,10,20,30,60]
#   9 + 4 + 29*5 = 9 + 4 + 145 = 158  ✓

ALPHA158_FIELDS: list[str] = []
# 9 KBAR
for _f in ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"]:
    ALPHA158_FIELDS.append(_f)
# 4 PRICE (normalized by close)
for _f in ["OPEN0", "HIGH0", "LOW0", "VWAP0"]:
    ALPHA158_FIELDS.append(_f)
# 29 rolling types × 5 windows
for _fname in [
    "ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN",
    "QTLU", "QTLD", "RANK", "RSV", "IMAX", "IMIN", "IMXD",
    "CORR", "CORD", "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD",
    "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD",
]:
    for _w in [5, 10, 20, 30, 60]:
        ALPHA158_FIELDS.append(f"{_fname}{_w}")

# Alpha360 factor names — 360 total
# CLOSE0..59, OPEN0..59, HIGH0..59, LOW0..59, VWAP0..59, VOLUME0..59
ALPHA360_FIELDS: list[str] = []
for _f in ["CLOSE", "OPEN", "HIGH", "LOW", "VWAP", "VOLUME"]:
    for _d in range(60):
        ALPHA360_FIELDS.append(f"{_f}{_d}")


# ---------------------------------------------------------------------------
# Module-level Qlib initialisation (shared across all QlibFactorStore instances)
# ---------------------------------------------------------------------------

_QLIB_INITIALIZED = False


def _ensure_qlib_init(qlib_dir: str) -> bool:
    """Initialise Qlib from *qlib_dir* if not already done.

    Returns ``True`` on success, ``False`` otherwise (never raises).
    """
    global _QLIB_INITIALIZED
    if _QLIB_INITIALIZED:
        return True
    try:
        import qlib  # type: ignore[import]
        from qlib.constant import REG_CN  # type: ignore[import]

        data_path = Path(qlib_dir).expanduser()
        if not (data_path / "calendars" / "day.txt").exists():
            return False
        qlib.init(provider_uri=str(data_path), region=REG_CN)
        _QLIB_INITIALIZED = True
        return True
    except Exception as exc:
        logger.warning("Qlib init failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# QlibFactorStore
# ---------------------------------------------------------------------------


class QlibFactorStore:
    """Compute Alpha158/Alpha360 via Qlib DataHandler. No custom factor code.

    Falls back gracefully when Qlib is not installed or the data directory
    has not been populated; in that case :py:attr:`is_ready` is ``False`` and
    all ``compute_*`` methods return an empty :class:`pandas.DataFrame`.

    LLM-generated factors can be registered at runtime via
    :py:meth:`register_llm_factor` and are included in
    :py:meth:`list_factors` and :py:meth:`compute_combined`.
    """

    def __init__(
        self,
        qlib_dir: str = "~/.qlib/qlib_data/cn_data",
        fallback_factor_store: Any = None,
    ) -> None:
        self._qlib_dir = qlib_dir
        self._fallback = fallback_factor_store
        self._llm_factors: dict[str, Any] = {}
        self._qlib_ready = _ensure_qlib_init(qlib_dir)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        """``True`` if Qlib was successfully initialised."""
        return self._qlib_ready

    # ------------------------------------------------------------------
    # Alpha158 / Alpha360 — pure Qlib DataHandler
    # ------------------------------------------------------------------

    def compute_alpha158(
        self,
        instruments: list[str] | str,
        start_time: str,
        end_time: str,
        fit_start_time: str | None = None,
        fit_end_time: str | None = None,
    ) -> pd.DataFrame:
        """Return Alpha158 feature matrix using Qlib's native DataHandler.

        Returns:
            DataFrame with MultiIndex(datetime, instrument), 158 columns.
            Preprocessing: Fillna → ProcessInf → DropnaLabel → CSRankNorm
            (per QuantaAlpha backtest.yaml).
            Returns empty DataFrame when Qlib is not ready or computation fails.
        """
        if not self._qlib_ready:
            logger.warning("Qlib not ready; returning empty DataFrame for Alpha158")
            return pd.DataFrame()
        try:
            from qlib.contrib.data.handler import Alpha158 as _Alpha158  # type: ignore[import]

            handler = _Alpha158(
                instruments=instruments,
                start_time=start_time,
                end_time=end_time,
                fit_start_time=fit_start_time or start_time,
                fit_end_time=fit_end_time or end_time,
                infer_processors=[
                    {"class": "Fillna",     "kwargs": {"fields_group": "feature"}},
                    {"class": "ProcessInf"},
                    {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
                ],
                learn_processors=[
                    {"class": "Fillna",     "kwargs": {"fields_group": "feature"}},
                    {"class": "ProcessInf"},
                    {"class": "DropnaLabel"},
                    {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
                    {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
                ],
            )
            return handler.fetch(data_key="infer")
        except Exception as exc:
            logger.error("Alpha158 computation failed: %s", exc)
            return pd.DataFrame()

    def compute_alpha360(
        self,
        instruments: list[str] | str,
        start_time: str,
        end_time: str,
    ) -> pd.DataFrame:
        """Return Alpha360 feature matrix.

        Returns:
            DataFrame with MultiIndex(datetime, instrument), 360 columns.
            Returns empty DataFrame when Qlib is not ready or computation fails.
        """
        if not self._qlib_ready:
            logger.warning("Qlib not ready; returning empty DataFrame for Alpha360")
            return pd.DataFrame()
        try:
            from qlib.contrib.data.handler import Alpha360 as _Alpha360  # type: ignore[import]

            handler = _Alpha360(
                instruments=instruments,
                start_time=start_time,
                end_time=end_time,
            )
            return handler.fetch(data_key="infer")
        except Exception as exc:
            logger.error("Alpha360 computation failed: %s", exc)
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # LLM factor registration
    # ------------------------------------------------------------------

    def register_llm_factor(
        self,
        name: str,
        compute_fn: Any,
        description: str = "",
    ) -> None:
        """Register an LLM-generated factor for inclusion in :py:meth:`compute_combined`.

        Args:
            name:        Unique factor name (used as column header).
            compute_fn:  Callable ``(bars: pd.DataFrame) -> pd.Series``.
            description: Optional human-readable description (unused at runtime).
        """
        self._llm_factors[name] = compute_fn
        logger.info(
            "Registered LLM factor: %s%s", name, f" — {description}" if description else ""
        )

    # ------------------------------------------------------------------
    # Combined computation (Qlib features + LLM factors)
    # ------------------------------------------------------------------

    def compute_combined(
        self,
        instruments: list[str] | str,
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
            instruments:         List of instrument codes (or a Qlib instrument string).
            start_time:          Start date string (``YYYY-MM-DD``).
            end_time:            End date string (``YYYY-MM-DD``).
            bars_dict:           Optional symbol→OHLCV mapping used to compute
                                 LLM factors (and as fallback input).
            factor_set:          ``"alpha158"`` or ``"alpha360"``.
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
                            result = result.rename(factor_name)
                            series_list.append(result)
                    except Exception as exc:
                        logger.warning(
                            "LLM factor '%s' failed for %s: %s", factor_name, sym, exc
                        )
                if series_list:
                    try:
                        llm_parts.append(
                            pd.concat(series_list, axis=0).to_frame(factor_name)
                        )
                    except Exception as exc:
                        logger.warning(
                            "Could not concat LLM factor '%s': %s", factor_name, exc
                        )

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
        if factor_set == "alpha360":
            return list(ALPHA360_FIELDS)
        # "alpha158", "combined", or any other value → Alpha158 + LLM factors
        return list(ALPHA158_FIELDS) + list(self._llm_factors.keys())
