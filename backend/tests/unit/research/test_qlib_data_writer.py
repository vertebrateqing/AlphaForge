"""Unit tests for QlibDataWriter."""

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
    """Return a minimal synthetic OHLCV DataFrame."""
    dates = pd.date_range("2023-01-03", periods=n, freq="B")
    close = base_price + np.arange(n, dtype=float) * 0.1
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": 1_000_000 + np.arange(n) * 1000,
        }
    )


def _make_bars_dict(
    symbols: list[str] | None = None, n: int = 30
) -> dict[str, pd.DataFrame]:
    symbols = symbols or ["000001", "000002"]
    return {sym: _make_bars(sym, n=n, base_price=10.0 + i) for i, sym in enumerate(symbols)}


# ---------------------------------------------------------------------------
# Test: write_bars creates correct directory structure
# ---------------------------------------------------------------------------


class TestQlibDataWriterDirectoryStructure:
    def test_creates_calendars_dir(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars_dict()
        writer.write_bars(bars)
        assert (tmp_path / "calendars").is_dir()

    def test_creates_instruments_dir(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars_dict()
        writer.write_bars(bars)
        assert (tmp_path / "instruments").is_dir()

    def test_creates_features_dirs_per_symbol(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        symbols = ["000001", "000002", "600519"]
        bars = _make_bars_dict(symbols=symbols)
        writer.write_bars(bars)
        for sym in symbols:
            assert (tmp_path / "features" / sym).is_dir(), f"Missing features dir for {sym}"

    def test_creates_all_bin_files_per_symbol(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars_dict(["000001"])
        writer.write_bars(bars)
        feat_dir = tmp_path / "features" / "000001"
        for field in _OHLCV_FIELDS:
            assert (feat_dir / f"{field}.bin").exists(), f"Missing {field}.bin"

    def test_returns_count_of_written_symbols(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars_dict(["000001", "000002", "000003"])
        count = writer.write_bars(bars)
        assert count == 3


# ---------------------------------------------------------------------------
# Test: calendar file
# ---------------------------------------------------------------------------


class TestCalendarFile:
    def test_calendar_contains_correct_dates(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        n = 10
        bars = {"000001": _make_bars("000001", n=n)}
        writer.write_bars(bars)

        cal_path = tmp_path / "calendars" / "day.txt"
        assert cal_path.exists()
        lines = [l.strip() for l in cal_path.read_text().splitlines() if l.strip()]
        assert len(lines) == n

    def test_calendar_dates_are_sorted(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        # Two symbols with overlapping but different date ranges
        dates_a = pd.date_range("2023-01-03", periods=15, freq="B")
        dates_b = pd.date_range("2023-01-10", periods=15, freq="B")
        df_a = _make_bars("A", n=len(dates_a))
        df_b = _make_bars("B", n=len(dates_b))
        df_a["date"] = dates_a.strftime("%Y-%m-%d")
        df_b["date"] = dates_b.strftime("%Y-%m-%d")

        writer.write_bars({"A": df_a, "B": df_b})
        lines = [
            l.strip()
            for l in (tmp_path / "calendars" / "day.txt").read_text().splitlines()
            if l.strip()
        ]
        assert lines == sorted(lines)

    def test_calendar_dates_are_unique(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars_dict(["A", "B"], n=20)  # same date range → overlapping
        writer.write_bars(bars)
        lines = [
            l.strip()
            for l in (tmp_path / "calendars" / "day.txt").read_text().splitlines()
            if l.strip()
        ]
        assert len(lines) == len(set(lines))

    def test_calendar_date_format_yyyy_mm_dd(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars({"000001": _make_bars("000001", n=5)})
        lines = [
            l.strip()
            for l in (tmp_path / "calendars" / "day.txt").read_text().splitlines()
            if l.strip()
        ]
        for date_str in lines:
            parts = date_str.split("-")
            assert len(parts) == 3
            assert len(parts[0]) == 4  # year
            assert len(parts[1]) == 2  # month
            assert len(parts[2]) == 2  # day


# ---------------------------------------------------------------------------
# Test: instruments file
# ---------------------------------------------------------------------------


class TestInstrumentsFile:
    def test_instruments_file_exists(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars(_make_bars_dict(["A"]))
        assert (tmp_path / "instruments" / "all.txt").exists()

    def test_instruments_file_contains_all_symbols(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        symbols = ["000001", "000002", "600519"]
        writer.write_bars(_make_bars_dict(symbols))
        content = (tmp_path / "instruments" / "all.txt").read_text()
        for sym in symbols:
            assert sym in content

    def test_instruments_line_format(self, tmp_path: Path) -> None:
        """Each line must be: SYMBOL\\tSTART_DATE\\tEND_DATE."""
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars({"000001": _make_bars("000001", n=10)})
        lines = [
            l.strip()
            for l in (tmp_path / "instruments" / "all.txt").read_text().splitlines()
            if l.strip()
        ]
        assert len(lines) == 1
        parts = lines[0].split("\t")
        assert len(parts) == 3, f"Expected 3 tab-separated fields, got: {parts}"
        sym, start, end = parts
        assert sym == "000001"
        # Dates should be YYYY-MM-DD
        assert len(start) == 10
        assert len(end) == 10
        assert start <= end


# ---------------------------------------------------------------------------
# Test: binary file content
# ---------------------------------------------------------------------------


class TestBinaryFileContent:
    def test_bin_file_readable_as_float32(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        n = 20
        writer.write_bars({"000001": _make_bars("000001", n=n)})
        bin_path = tmp_path / "features" / "000001" / "close.bin"
        raw = bin_path.read_bytes()
        count = len(raw) // 4
        values = struct.unpack(f"<{count}f", raw)
        assert len(values) == n

    def test_bin_file_length_equals_calendar_length(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        # Two symbols with different number of bars → global calendar is union
        df_a = _make_bars("A", n=10)
        df_b = _make_bars("B", n=20)
        writer.write_bars({"A": df_a, "B": df_b})

        cal_lines = [
            l.strip()
            for l in (tmp_path / "calendars" / "day.txt").read_text().splitlines()
            if l.strip()
        ]
        n_cal = len(cal_lines)

        for sym in ["A", "B"]:
            bin_path = tmp_path / "features" / sym / "close.bin"
            raw = bin_path.read_bytes()
            assert len(raw) == n_cal * 4, (
                f"Symbol {sym}: bin length {len(raw)} != calendar length {n_cal*4}"
            )

    def test_factor_field_is_all_ones(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        n = 10
        writer.write_bars({"000001": _make_bars("000001", n=n)})
        bin_path = tmp_path / "features" / "000001" / "factor.bin"
        raw = bin_path.read_bytes()
        count = len(raw) // 4
        values = struct.unpack(f"<{count}f", raw)
        assert all(v == pytest.approx(1.0) for v in values)

    def test_close_values_match_input(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars("000001", n=10, base_price=20.0)
        writer.write_bars({"000001": bars})

        bin_path = tmp_path / "features" / "000001" / "close.bin"
        raw = bin_path.read_bytes()
        count = len(raw) // 4
        values = list(struct.unpack(f"<{count}f", raw))
        # Non-zero values should match input closes
        nonzero = [v for v in values if v != 0.0]
        expected = bars["close"].astype("float32").tolist()
        assert nonzero == pytest.approx(expected, rel=1e-4)

    def test_bin_uses_little_endian(self, tmp_path: Path) -> None:
        """Verify little-endian: manually parse first float32 and compare."""
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = _make_bars("000001", n=5, base_price=100.0)
        writer.write_bars({"000001": bars})
        bin_path = tmp_path / "features" / "000001" / "close.bin"
        raw = bin_path.read_bytes()
        # Find the first non-zero float at the appropriate calendar offset
        # All 5 rows should be at the start of the calendar
        val_le = struct.unpack_from("<f", raw, 0)[0]
        val_be = struct.unpack_from(">f", raw, 0)[0]
        expected_first_close = float(np.float32(bars["close"].iloc[0]))
        # Little-endian should match; big-endian should not (unless value is NaN/0)
        assert val_le == pytest.approx(expected_first_close, rel=1e-4)


# ---------------------------------------------------------------------------
# Test: is_initialized
# ---------------------------------------------------------------------------


class TestIsInitialized:
    def test_returns_false_before_write(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        assert writer.is_initialized() is False

    def test_returns_true_after_write(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        writer.write_bars(_make_bars_dict())
        assert writer.is_initialized() is True

    def test_returns_false_partial_structure(self, tmp_path: Path) -> None:
        """Only creating calendar dir without instruments should return False."""
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        (tmp_path / "calendars").mkdir(parents=True)
        (tmp_path / "calendars" / "day.txt").write_text("2023-01-03\n")
        # instruments dir NOT created
        assert writer.is_initialized() is False


# ---------------------------------------------------------------------------
# Test: overwrite flag
# ---------------------------------------------------------------------------


class TestOverwriteFlag:
    def test_overwrite_false_skips_existing_symbol(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = {"000001": _make_bars("000001", n=10)}
        writer.write_bars(bars, overwrite=False)

        # Overwrite the close.bin manually to mark it
        bin_path = tmp_path / "features" / "000001" / "close.bin"
        original_content = bin_path.read_bytes()
        bin_path.write_bytes(b"\xff" * len(original_content))

        # Second write with overwrite=False → should NOT touch the file
        writer.write_bars(bars, overwrite=False)
        assert bin_path.read_bytes() == b"\xff" * len(original_content)

    def test_overwrite_true_rewrites_existing_symbol(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        bars = {"000001": _make_bars("000001", n=10)}
        writer.write_bars(bars, overwrite=False)

        bin_path = tmp_path / "features" / "000001" / "close.bin"
        bin_path.write_bytes(b"\xff" * bin_path.stat().st_size)

        writer.write_bars(bars, overwrite=True)
        content = bin_path.read_bytes()
        # Should no longer be all 0xff
        assert content != b"\xff" * len(content)


# ---------------------------------------------------------------------------
# Test: edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_bars_dict_returns_zero(self, tmp_path: Path) -> None:
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        count = writer.write_bars({})
        assert count == 0

    def test_date_as_index(self, tmp_path: Path) -> None:
        """DataFrame with date as the index (not a column) should still work."""
        bars = _make_bars("000001", n=10)
        bars = bars.set_index("date")  # date becomes index, not column
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        count = writer.write_bars({"000001": bars})
        assert count == 1
        assert (tmp_path / "features" / "000001" / "close.bin").exists()

    def test_single_row_dataframe(self, tmp_path: Path) -> None:
        bars = _make_bars("000001", n=1)
        writer = QlibDataWriter(qlib_dir=str(tmp_path))
        count = writer.write_bars({"000001": bars})
        assert count == 1
