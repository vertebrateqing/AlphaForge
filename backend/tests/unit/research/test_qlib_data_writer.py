"""Unit tests for QlibDataWriter (updated for Qlib 0.9.7 binary format).

Qlib 0.9.7 binary format:
  - File path: features/{symbol_lower}/{field}.day.bin
  - Content: first float32 = start_index (calendar position of first data point),
             then N float32 values from start_index onwards.
  - Symbol: SH prefix for 6xx/9xx codes, SZ for others.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.research.qlib_data_writer import QlibDataWriter, _OHLCV_FIELDS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bars(symbol: str, n: int = 30, base_price: float = 10.0) -> pd.DataFrame:
    dates = pd.date_range("2023-01-03", periods=n, freq="B")
    close = base_price + np.arange(n, dtype=float) * 0.1
    return pd.DataFrame({
        "date":   dates.strftime("%Y-%m-%d"),
        "open":   close * 0.99,
        "high":   close * 1.01,
        "low":    close * 0.98,
        "close":  close,
        "volume": 1_000_000 + np.arange(n) * 1000,
    })


def _make_bars_dict(symbols=None, n=30):
    symbols = symbols or ["000001", "000002"]
    return {sym: _make_bars(sym, n=n, base_price=10.0 + i) for i, sym in enumerate(symbols)}


def _qlib_sym(code: str) -> str:
    """Expected Qlib symbol (lowercase dir name)."""
    if code.startswith(("6", "9")):
        return f"sh{code}"
    return f"sz{code}"


def _read_bin(path: Path):
    """Read Qlib 0.9.7 binary: first float32 = start_index, rest = values."""
    raw = path.read_bytes()
    start_idx = struct.unpack_from("<f", raw, 0)[0]
    values = list(struct.unpack_from(f"<{(len(raw) - 4) // 4}f", raw, 4))
    return int(start_idx), values


# ---------------------------------------------------------------------------
# Directory structure
# ---------------------------------------------------------------------------


class TestQlibDataWriterDirectoryStructure:
    def test_creates_calendars_dir(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars(_make_bars_dict())
        assert (tmp_path / "calendars").is_dir()

    def test_creates_instruments_dir(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars(_make_bars_dict())
        assert (tmp_path / "instruments").is_dir()

    def test_creates_features_dirs_per_symbol(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        symbols = ["000001", "000002", "600519"]
        writer.write_bars(_make_bars_dict(symbols=symbols))
        for sym in symbols:
            expected_dir = tmp_path / "features" / _qlib_sym(sym)
            assert expected_dir.is_dir(), f"Missing features dir for {sym} (expected {_qlib_sym(sym)})"

    def test_creates_all_bin_files_per_symbol(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars(_make_bars_dict(["000001"]))
        feat_dir = tmp_path / "features" / "sz000001"
        for field in _OHLCV_FIELDS:
            assert (feat_dir / f"{field}.day.bin").exists(), f"Missing {field}.day.bin"

    def test_returns_count_of_written_symbols(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        count = writer.write_bars(_make_bars_dict(["000001", "000002", "000003"]))
        assert count == 3


# ---------------------------------------------------------------------------
# Calendar file
# ---------------------------------------------------------------------------


class TestCalendarFile:
    def test_calendar_contains_correct_dates(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        n = 10
        writer.write_bars({"000001": _make_bars("000001", n=n)})
        cal_path = tmp_path / "calendars" / "day.txt"
        assert cal_path.exists()
        lines = [l.strip() for l in cal_path.read_text().splitlines() if l.strip()]
        assert len(lines) == n

    def test_calendar_dates_are_sorted(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        dates_a = pd.date_range("2023-01-03", periods=15, freq="B")
        dates_b = pd.date_range("2023-01-10", periods=15, freq="B")
        df_a = _make_bars("000001", n=len(dates_a))
        df_b = _make_bars("000002", n=len(dates_b))
        df_a["date"] = dates_a.strftime("%Y-%m-%d")
        df_b["date"] = dates_b.strftime("%Y-%m-%d")
        writer.write_bars({"000001": df_a, "000002": df_b})
        lines = [l.strip() for l in (tmp_path / "calendars" / "day.txt").read_text().splitlines() if l.strip()]
        assert lines == sorted(lines)

    def test_calendar_dates_are_unique(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars(_make_bars_dict(["000001", "000002"], n=20))
        lines = [l.strip() for l in (tmp_path / "calendars" / "day.txt").read_text().splitlines() if l.strip()]
        assert len(lines) == len(set(lines))

    def test_calendar_date_format_yyyy_mm_dd(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars({"000001": _make_bars("000001", n=5)})
        lines = [l.strip() for l in (tmp_path / "calendars" / "day.txt").read_text().splitlines() if l.strip()]
        for date_str in lines:
            parts = date_str.split("-")
            assert len(parts) == 3
            assert len(parts[0]) == 4
            assert len(parts[1]) == 2
            assert len(parts[2]) == 2


# ---------------------------------------------------------------------------
# Instruments file
# ---------------------------------------------------------------------------


class TestInstrumentsFile:
    def test_instruments_file_exists(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars(_make_bars_dict(["000001"]))
        assert (tmp_path / "instruments" / "all.txt").exists()

    def test_instruments_file_contains_all_symbols(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        symbols = ["000001", "000002", "600519"]
        writer.write_bars(_make_bars_dict(symbols))
        content = (tmp_path / "instruments" / "all.txt").read_text()
        for sym in symbols:
            assert _qlib_sym(sym).upper() in content.upper()

    def test_instruments_line_format(self, tmp_path):
        """Each line: SYMBOL\\tSTART_DATE\\tEND_DATE (SH/SZ prefix, tab-separated)."""
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars({"600519": _make_bars("600519", n=10)})
        lines = [l.strip() for l in (tmp_path / "instruments" / "all.txt").read_text().splitlines() if l.strip()]
        assert len(lines) == 1
        parts = lines[0].split("\t")
        assert len(parts) == 3, f"Expected 3 tab-separated fields, got: {parts}"
        sym, start, end = parts
        assert sym.upper() == "SH600519"
        assert len(start) == 10
        assert len(end) == 10
        assert start <= end


# ---------------------------------------------------------------------------
# Binary file content (Qlib 0.9.7 format: start_index header + values)
# ---------------------------------------------------------------------------


class TestBinaryFileContent:
    def test_bin_file_readable_as_float32(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        n = 20
        writer.write_bars({"000001": _make_bars("000001", n=n)})
        bin_path = tmp_path / "features" / "sz000001" / "close.day.bin"
        assert bin_path.exists()
        raw = bin_path.read_bytes()
        # File = 4-byte header + N*4 bytes data
        count = (len(raw) - 4) // 4
        assert count > 0

    def test_bin_file_length_equals_calendar_length(self, tmp_path):
        """data portion + start_index == calendar length."""
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        df_a = _make_bars("000001", n=10)
        df_b = _make_bars("000002", n=20)
        writer.write_bars({"000001": df_a, "000002": df_b})

        cal_lines = [l.strip() for l in (tmp_path / "calendars" / "day.txt").read_text().splitlines() if l.strip()]
        n_cal = len(cal_lines)

        for sym, expected_dir in [("000001", "sz000001"), ("000002", "sz000002")]:
            bin_path = tmp_path / "features" / expected_dir / "close.day.bin"
            raw = bin_path.read_bytes()
            start_idx = int(struct.unpack_from("<f", raw, 0)[0])
            n_data = (len(raw) - 4) // 4
            assert start_idx + n_data == n_cal, (
                f"{sym}: start_idx={start_idx} + n_data={n_data} != n_cal={n_cal}"
            )

    def test_factor_field_is_all_ones(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars({"000001": _make_bars("000001", n=10)})
        bin_path = tmp_path / "features" / "sz000001" / "factor.day.bin"
        _, values = _read_bin(bin_path)
        nonzero = [v for v in values if v != 0.0]
        assert all(v == pytest.approx(1.0) for v in nonzero)

    def test_close_values_match_input(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars("000001", n=10, base_price=20.0)
        writer.write_bars({"000001": bars})
        bin_path = tmp_path / "features" / "sz000001" / "close.day.bin"
        _, values = _read_bin(bin_path)
        nonzero = [v for v in values if v != 0.0]
        expected = bars["close"].astype("float32").tolist()
        assert nonzero == pytest.approx(expected, rel=1e-4)

    def test_bin_uses_little_endian(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars("000001", n=5, base_price=100.0)
        writer.write_bars({"000001": bars})
        bin_path = tmp_path / "features" / "sz000001" / "close.day.bin"
        raw = bin_path.read_bytes()
        # First float32 after the header (offset 4) = first close value
        val_le = struct.unpack_from("<f", raw, 4)[0]
        expected = float(np.float32(bars["close"].iloc[0]))
        assert val_le == pytest.approx(expected, rel=1e-4)


# ---------------------------------------------------------------------------
# is_initialized
# ---------------------------------------------------------------------------


class TestIsInitialized:
    def test_returns_false_before_write(self, tmp_path):
        assert QlibDataWriter(qlib_dir=str(tmp_path)).is_initialized() is False

    def test_returns_true_after_write(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars(_make_bars_dict())
        assert writer.is_initialized() is True

    def test_returns_false_partial_structure(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        (tmp_path / "calendars").mkdir(parents=True)
        (tmp_path / "calendars" / "day.txt").write_text("2023-01-03\n")
        assert writer.is_initialized() is False


# ---------------------------------------------------------------------------
# Overwrite flag
# ---------------------------------------------------------------------------


class TestOverwriteFlag:
    def test_overwrite_false_skips_existing_symbol(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = {"000001": _make_bars("000001", n=10)}
        writer.write_bars(bars, overwrite=False)

        bin_path = tmp_path / "features" / "sz000001" / "close.day.bin"
        original = bin_path.read_bytes()
        bin_path.write_bytes(b"\xff" * len(original))

        writer.write_bars(bars, overwrite=False)
        assert bin_path.read_bytes() == b"\xff" * len(original)

    def test_overwrite_true_rewrites_existing_symbol(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = {"000001": _make_bars("000001", n=10)}
        writer.write_bars(bars, overwrite=False)

        bin_path = tmp_path / "features" / "sz000001" / "close.day.bin"
        bin_path.write_bytes(b"\xff" * bin_path.stat().st_size)

        writer.write_bars(bars, overwrite=True)
        assert bin_path.read_bytes() != b"\xff" * bin_path.stat().st_size


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_bars_dict_returns_zero(self, tmp_path):
        assert QlibDataWriter(qlib_dir=str(tmp_path)).write_bars({}) == 0

    def test_date_as_index(self, tmp_path):
        bars = _make_bars("000001", n=10).set_index("date")
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        count = writer.write_bars({"000001": bars})
        assert count == 1
        assert (tmp_path / "features" / "sz000001" / "close.day.bin").exists()

    def test_single_row_dataframe(self, tmp_path):
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        assert writer.write_bars({"000001": _make_bars("000001", n=1)}) == 1
