"""QlibDataWriter — converts AkShare OHLCV DataFrames to Qlib binary format."""

from __future__ import annotations

import logging
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# M2 fix: include vwap so Alpha158's VWAP-based factors (VWAP0, WVMA*) are computed
# correctly. vwap = (open+high+low+close)/4 when tick-level amount/volume unavailable.
_OHLCV_FIELDS = ["open", "high", "low", "close", "volume", "factor", "vwap"]


class QlibDataWriter:
    """Convert AkShare OHLCV DataFrames to Qlib binary (.bin) format.

    Qlib binary format:
    - ``features/{SYMBOL}/open.bin`` … one float32 per trading day, little-endian.
    - ``calendars/day.txt``          — one YYYY-MM-DD per line.
    - ``instruments/all.txt``        — ``{SYMBOL}\\t{start}\\t{end}`` per line.
    """

    def __init__(self, qlib_dir: str = "~/.qlib/qlib_data/cn_data") -> None:
        self.qlib_dir: Path = Path(qlib_dir).expanduser()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def write_bars(
        self,
        bars_dict: dict[str, pd.DataFrame],
        overwrite: bool = False,
    ) -> int:
        """Write all symbols to Qlib binary format.

        Args:
            bars_dict: Mapping of symbol → DataFrame with columns
                ``date, open, high, low, close, volume`` (and optionally ``amount``).
                ``date`` may be a column or the index; values should be strings or
                date-like objects in YYYY-MM-DD format.
            overwrite: If *False* (default) skip a symbol whose feature directory
                already exists.  If *True* always (re)write.

        Returns:
            Number of symbols successfully written.
        """
        if not bars_dict:
            logger.warning("write_bars called with empty bars_dict")
            return 0

        # Normalise each DataFrame: ensure "date" is a column of str "YYYY-MM-DD"
        normalised: dict[str, pd.DataFrame] = {}
        for sym, df in bars_dict.items():
            df = df.copy()
            if "date" not in df.columns:
                # date might be the index
                df = df.reset_index()
                if "date" not in df.columns:
                    # try the first column
                    df = df.rename(columns={df.columns[0]: "date"})
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df.sort_values("date").drop_duplicates("date")
            normalised[sym] = df

        # 1. Collect global calendar (union of all dates across all symbols)
        all_dates: set[str] = set()
        for df in normalised.values():
            all_dates.update(df["date"].tolist())
        sorted_dates: list[str] = sorted(all_dates)

        # 2. Write calendars/day.txt
        self._write_calendar(sorted_dates)

        # 3. Build global date→index mapping for alignment
        date_to_idx: dict[str, int] = {d: i for i, d in enumerate(sorted_dates)}
        n_days = len(sorted_dates)

        # 4. Write each symbol
        written = 0
        instruments: list[tuple[str, str, str]] = []  # (symbol, start, end)
        for sym, df in normalised.items():
            try:
                # Qlib CN region uses SH/SZ prefix: 600xxx→SH600xxx, others→SZ0xxxxx
                qlib_sym = self._to_qlib_symbol(sym)
                # Qlib FileFeatureStorage expects lowercase dir + ".{freq}.bin" suffix
                # e.g. features/sh600519/close.day.bin  (NOT SH600519/close.bin)
                feat_dir = self.qlib_dir / "features" / qlib_sym.lower()
                if feat_dir.exists() and not overwrite:
                    logger.debug("Skipping %s (already exists, overwrite=False)", sym)
                    start_d = df["date"].iloc[0]
                    end_d = df["date"].iloc[-1]
                    instruments.append((qlib_sym, start_d, end_d))
                    written += 1
                    continue

                feat_dir.mkdir(parents=True, exist_ok=True)

                start_d = df["date"].iloc[0]
                end_d = df["date"].iloc[-1]

                # Build per-field float arrays aligned to global calendar
                date_col = df["date"].tolist()
                sym_idx = [date_to_idx[d] for d in date_col]

                for field in _OHLCV_FIELDS:
                    # L2 fix: use NaN initialization so we can distinguish "stock not yet
                    # listed" (NaN) from "legitimately zero" (e.g. volume=0 on suspension).
                    arr = np.full(n_days, np.nan, dtype=np.float32)
                    if field == "factor":
                        values = np.ones(len(df), dtype=np.float32)
                    elif field == "vwap":
                        # M2 fix: approximate VWAP from OHLC when tick data unavailable
                        if all(c in df.columns for c in ("open", "high", "low", "close")):
                            values = ((df["open"] + df["high"] + df["low"] + df["close"]) / 4
                                      ).astype(np.float32).to_numpy()
                        else:
                            values = df["close"].astype(np.float32).to_numpy()
                    else:
                        if field not in df.columns:
                            logger.warning(
                                "Field '%s' missing for symbol %s; filling with NaN", field, sym
                            )
                            values = np.full(len(df), np.nan, dtype=np.float32)
                        else:
                            values = df[field].astype(np.float32).to_numpy()
                    for local_i, global_i in enumerate(sym_idx):
                        arr[global_i] = values[local_i]

                    # Detect first valid index before zeroing NaNs (NaN = not yet listed)
                    first_valid_idx = next(
                        (i for i, v in enumerate(arr) if not np.isnan(v)), 0
                    )
                    arr = np.nan_to_num(arr, nan=0.0)
                    bin_path = feat_dir / f"{field}.day.bin"
                    with open(bin_path, "wb") as fh:
                        # Header: start_index as float32
                        fh.write(struct.pack("<f", float(first_valid_idx)))
                        # Data: values from start_index onwards
                        fh.write(struct.pack(f"<{n_days - first_valid_idx}f",
                                             *arr[first_valid_idx:]))

                instruments.append((qlib_sym, start_d, end_d))
                written += 1
                logger.debug("Wrote symbol %s → %s (%d rows)", sym, qlib_sym, len(df))

            except Exception as exc:
                logger.error("Failed to write symbol %s: %s", sym, exc)

        # 5. Write instruments/all.txt
        self._write_instruments(instruments)

        logger.info("QlibDataWriter: wrote %d / %d symbols", written, len(bars_dict))
        return written

    def init_qlib(self) -> None:
        """Initialize Qlib with this writer's data directory.

        Raises:
            ImportError: if Qlib is not installed.
            RuntimeError: if the data directory has not been populated yet.
        """
        try:
            import qlib  # type: ignore[import]
            from qlib.constant import REG_CN  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "pyqlib is not installed. Run: pip install pyqlib>=0.9.0,<1.0"
            ) from exc

        if not self.is_initialized():
            raise RuntimeError(
                f"Qlib data directory not initialised at {self.qlib_dir}. "
                "Call write_bars() first."
            )
        qlib.init(provider_uri=str(self.qlib_dir), region=REG_CN)
        logger.info("Qlib initialised from %s", self.qlib_dir)

    def is_initialized(self) -> bool:
        """Return True if the data directory contains the required structure."""
        return (
            (self.qlib_dir / "calendars" / "day.txt").exists()
            and (self.qlib_dir / "instruments").exists()
        )

    @staticmethod
    def _to_qlib_symbol(code: str) -> str:
        """Convert 6-digit A-share code to Qlib CN format (SH/SZ prefix).

        Qlib CN region stores instruments as SH600519, SZ000001, etc.
        Shanghai: codes starting with 6 or 9 → SH prefix
        Shenzhen: codes starting with 0, 1, 2, 3 → SZ prefix
        """
        code = code.strip().upper()
        if code.startswith(("SH", "SZ")):
            return code
        if code.startswith(("6", "9")):
            return f"SH{code}"
        return f"SZ{code}"

    def download_cn_data(self) -> None:
        """Download Qlib CN data using Qlib's official script (chenditc community source)."""
        import subprocess
        import sys

        cmd = [
            sys.executable, "-m", "qlib.cli.data",
            "qlib_data", "--target_dir", str(self.qlib_dir), "--region", "cn",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning(
                "Official download failed, using community source: %s", result.stderr[:200]
            )
            # Fallback: community source wget
            import urllib.request

            url = "https://github.com/chenditc/investment_data/releases/latest/download/qlib_bin.tar.gz"
            logger.info("Downloading from %s", url)
            tarball = "/tmp/qlib_bin.tar.gz"
            urllib.request.urlretrieve(url, tarball)
            import tarfile

            with tarfile.open(tarball, "r:gz") as tf:
                tf.extractall(str(self.qlib_dir))
            logger.info("Qlib CN data downloaded to %s", self.qlib_dir)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _write_calendar(self, sorted_dates: list[str]) -> None:
        cal_dir = self.qlib_dir / "calendars"
        cal_dir.mkdir(parents=True, exist_ok=True)
        cal_path = cal_dir / "day.txt"
        with open(cal_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(sorted_dates))
            if sorted_dates:
                fh.write("\n")
        logger.debug("Wrote calendar with %d dates → %s", len(sorted_dates), cal_path)

    def _write_instruments(
        self, instruments: list[tuple[str, str, str]]
    ) -> None:
        inst_dir = self.qlib_dir / "instruments"
        inst_dir.mkdir(parents=True, exist_ok=True)
        inst_path = inst_dir / "all.txt"
        with open(inst_path, "w", encoding="utf-8") as fh:
            for sym, start, end in instruments:
                fh.write(f"{sym}\t{start}\t{end}\n")
        logger.debug("Wrote instruments file with %d symbols → %s", len(instruments), inst_path)
