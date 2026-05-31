"""Qlib data preparation utilities.

This module provides stubs for bridging AlphaForge's MongoDB/Parquet
market data into Qlib-compatible binary format.  In production, the
full Qlib workflow (dump_bin.py, DataHandler, DatasetH) is orchestrated
here.

References:
    - Qlib documentation: https://qlib.readthedocs.io/
    - AkShare to Qlib conversion examples in docs/RESEARCH.md
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from app.config import settings

logger = logging.getLogger(__name__)


class QlibAdapter:
    """Bridge between AlphaForge data layer and Qlib binary format.

    Args:
        provider_uri: Path to Qlib binary data directory.
        region: Qlib region code ("cn" for China A-share).
    """

    def __init__(self, provider_uri: str | None = None, region: str = "cn") -> None:
        self.provider_uri = provider_uri or settings.qlib_provider_uri
        self.region = region
        self._initialized = False

    def init_qlib(self) -> None:
        """Initialize Qlib with provider URI and region.

        Stub: logs initialization parameters.  In production this calls
        ``qlib.init(provider_uri=..., region=...)``.
        """
        try:
            import qlib
            from qlib.constant import REG_CN

            reg = REG_CN if self.region == "cn" else self.region
            qlib.init(provider_uri=self.provider_uri, region=reg)
            self._initialized = True
            logger.info("Qlib initialized: uri=%s region=%s", self.provider_uri, self.region)
        except ImportError:
            logger.warning("pyqlib is not installed; QlibAdapter operates in stub mode.")
            self._initialized = False

    def dump_from_dataframe(
        self,
        df: pd.DataFrame,
        fields: list[str],
        instruments: list[str] | None = None,
    ) -> None:
        """Convert a DataFrame into Qlib binary format under *provider_uri*.

        Expected *df* columns:
            ``symbol``, ``date``, ``open``, ``close``, ``high``, ``low``, ``volume``

        Stub: writes a Parquet cache file and logs the operation.
        """
        if df.empty:
            logger.warning("dump_from_dataframe received empty DataFrame.")
            return

        out_dir = Path(self.provider_uri)
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_path = out_dir / "alphaforge_dump_cache.parquet"
        df.to_parquet(cache_path, index=False)
        logger.info(
            "Stub: dumped %d rows (%d instruments) to %s",
            len(df),
            len(instruments) if instruments else df["symbol"].nunique(),
            cache_path,
        )

    def get_data_handler(
        self,
        handler_class: str,
        start_time: str,
        end_time: str,
        fit_start_time: str,
        fit_end_time: str,
        instruments: str = "csi300",
    ) -> Any:
        """Instantiate a Qlib DataHandler (Alpha158, Alpha360, or custom).

        Stub: returns a dict with configuration parameters.  In production
        this dynamically imports the handler class from Qlib.
        """
        if not self._initialized:
            self.init_qlib()

        config = {
            "handler_class": handler_class,
            "start_time": start_time,
            "end_time": end_time,
            "fit_start_time": fit_start_time,
            "fit_end_time": fit_end_time,
            "instruments": instruments,
            "provider_uri": self.provider_uri,
        }
        logger.info("Stub: returning DataHandler config for %s", handler_class)
        return config

    def prepare_dataset(
        self,
        handler_class: str,
        start_time: str,
        end_time: str,
        fit_start_time: str,
        fit_end_time: str,
        instruments: str = "csi300",
        label_horizon: int = 5,
    ) -> dict[str, Any]:
        """Prepare a Qlib DatasetH configuration dictionary.

        The returned dict can be passed to the model trainer for
        ``model.fit(dataset)`` and ``model.predict(dataset)``.
        """
        handler = self.get_data_handler(
            handler_class=handler_class,
            start_time=start_time,
            end_time=end_time,
            fit_start_time=fit_start_time,
            fit_end_time=fit_end_time,
            instruments=instruments,
        )
        dataset_config = {
            "handler": handler,
            "label_horizon": label_horizon,
            "segments": {
                "train": (start_time, fit_end_time),
                "valid": (fit_end_time, end_time),
            },
        }
        logger.info("Stub: prepared dataset config for %s", handler_class)
        return dataset_config
