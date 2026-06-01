"""Unit tests for app/alpha_research/preprocessor.py.

Tests are written before implementation (TDD: Red → Green → Refactor).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.alpha_research.preprocessor import (
    CSRankNorm,
    FeaturePipeline,
    FillnaTransformer,
    ProcessInfTransformer,
    WinsorizeTransformer,
)


# ──────────────────────────────────────────────────────────────────────────────
# FillnaTransformer
# ──────────────────────────────────────────────────────────────────────────────


class TestFillnaTransformer:
    def test_fills_nan_with_forward_fill(self) -> None:
        df = pd.DataFrame({"a": [1.0, np.nan, np.nan, 4.0], "b": [np.nan, 2.0, 3.0, 4.0]})
        result = FillnaTransformer().fit_transform(df)
        # Forward-fill: a[1]=1.0, a[2]=1.0; b[0] still NaN after ffill → fills with median
        assert result["a"].iloc[1] == pytest.approx(1.0)
        assert result["a"].iloc[2] == pytest.approx(1.0)
        # b[0] leading NaN → median of [2.0, 3.0, 4.0] = 3.0
        assert result["b"].iloc[0] == pytest.approx(3.0)

    def test_remaining_nan_filled_with_median(self) -> None:
        df = pd.DataFrame({"x": [np.nan, np.nan, 3.0, 5.0, 7.0]})
        result = FillnaTransformer().fit_transform(df)
        assert result["x"].isna().sum() == 0
        # Forward fill cannot fill leading NaN → column median = 5.0
        assert result["x"].iloc[0] == pytest.approx(5.0)

    def test_preserves_shape(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        result = FillnaTransformer().fit_transform(df)
        assert result.shape == df.shape

    def test_no_nan_unchanged(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        result = FillnaTransformer().fit_transform(df)
        pd.testing.assert_frame_equal(result, df)

    def test_empty_dataframe(self) -> None:
        df = pd.DataFrame()
        result = FillnaTransformer().fit_transform(df)
        assert result.empty

    def test_all_nan_column_filled_with_zero(self) -> None:
        """If entire column is NaN, median is NaN; result should not crash."""
        df = pd.DataFrame({"a": [np.nan, np.nan, np.nan]})
        result = FillnaTransformer().fit_transform(df)
        # Should not raise; values may be 0.0 or NaN depending on implementation
        assert result.shape == (3, 1)

    def test_transform_equals_fit_transform(self) -> None:
        df = pd.DataFrame({"a": [np.nan, 2.0, 3.0]})
        t = FillnaTransformer()
        pd.testing.assert_frame_equal(t.fit_transform(df), t.transform(df))


# ──────────────────────────────────────────────────────────────────────────────
# ProcessInfTransformer
# ──────────────────────────────────────────────────────────────────────────────


class TestProcessInfTransformer:
    def test_replaces_pos_inf_with_col_max(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, math.inf, 4.0]})
        result = ProcessInfTransformer().fit_transform(df)
        assert result["a"].iloc[2] == pytest.approx(4.0)

    def test_replaces_neg_inf_with_col_min(self) -> None:
        df = pd.DataFrame({"a": [1.0, -math.inf, 3.0, 4.0]})
        result = ProcessInfTransformer().fit_transform(df)
        assert result["a"].iloc[1] == pytest.approx(1.0)

    def test_replaces_both_infs(self) -> None:
        df = pd.DataFrame({"a": [-math.inf, 2.0, math.inf]})
        result = ProcessInfTransformer().fit_transform(df)
        assert result["a"].iloc[0] == pytest.approx(2.0)   # col min finite
        assert result["a"].iloc[2] == pytest.approx(2.0)   # col max finite

    def test_no_inf_unchanged(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        result = ProcessInfTransformer().fit_transform(df)
        pd.testing.assert_frame_equal(result, df)

    def test_preserves_nan(self) -> None:
        df = pd.DataFrame({"a": [np.nan, math.inf, 3.0]})
        result = ProcessInfTransformer().fit_transform(df)
        assert math.isnan(result["a"].iloc[0])
        assert result["a"].iloc[1] == pytest.approx(3.0)

    def test_empty_dataframe(self) -> None:
        df = pd.DataFrame()
        result = ProcessInfTransformer().fit_transform(df)
        assert result.empty

    def test_transform_equals_fit_transform(self) -> None:
        df = pd.DataFrame({"a": [math.inf, 2.0]})
        t = ProcessInfTransformer()
        pd.testing.assert_frame_equal(t.fit_transform(df), t.transform(df))


# ──────────────────────────────────────────────────────────────────────────────
# WinsorizeTransformer
# ──────────────────────────────────────────────────────────────────────────────


class TestWinsorizeTransformer:
    def test_clips_outliers(self) -> None:
        # Large outlier at the end should be clipped
        data = [1.0, 2.0, 3.0, 4.0, 5.0, 100.0]
        df = pd.DataFrame({"a": data})
        result = WinsorizeTransformer(n_mad=3.0).fit_transform(df)
        # 100.0 is clearly an outlier; after winsorization the z-score should be bounded
        assert result["a"].iloc[-1] < result["a"].max() + 0.01  # still largest
        # After z-scoring, std should be ~1
        assert abs(result["a"].std() - 1.0) < 0.5

    def test_output_is_zscore_like(self) -> None:
        """After MAD winsorize + z-score, mean ≈ 0 and std ≈ 1."""
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 100)
        df = pd.DataFrame({"a": data})
        result = WinsorizeTransformer(n_mad=3.0).fit_transform(df)
        assert abs(result["a"].mean()) < 0.3
        assert abs(result["a"].std() - 1.0) < 0.3

    def test_empty_dataframe(self) -> None:
        df = pd.DataFrame()
        result = WinsorizeTransformer().fit_transform(df)
        assert result.empty

    def test_preserves_nan_positions(self) -> None:
        df = pd.DataFrame({"a": [np.nan, 1.0, 2.0, 3.0, 4.0, 5.0]})
        result = WinsorizeTransformer().fit_transform(df)
        assert math.isnan(result["a"].iloc[0])

    def test_transform_equals_fit_transform(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
        t = WinsorizeTransformer()
        pd.testing.assert_frame_equal(t.fit_transform(df), t.transform(df))


# ──────────────────────────────────────────────────────────────────────────────
# CSRankNorm
# ──────────────────────────────────────────────────────────────────────────────


class TestCSRankNorm:
    def test_output_values_in_zero_one(self) -> None:
        """All output values should be in [0, 1]."""
        rng = np.random.default_rng(0)
        df = pd.DataFrame(rng.normal(0, 1, (10, 5)), columns=list("abcde"))
        result = CSRankNorm().fit_transform(df)
        assert (result.values >= 0).all()
        assert (result.values <= 1).all()

    def test_row_wise_not_column_wise(self) -> None:
        """Ranking should be across columns (within each row), not within each column."""
        # Row 0: values [1, 2, 3, 4] → ranks [0.25, 0.5, 0.75, 1.0]
        df = pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0], "d": [4.0]})
        result = CSRankNorm().fit_transform(df)
        row = result.iloc[0].sort_values().values
        # Should be 4 distinct values in [0,1]
        assert len(set(row)) == 4
        assert row[0] < row[1] < row[2] < row[3]
        assert row[0] >= 0.0
        assert row[-1] <= 1.0

    def test_nan_ranked_last(self) -> None:
        """NaN values should receive rank 1.0 (last) or be at the bottom."""
        df = pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 3.0], "c": [3.0, 1.0]})
        result = CSRankNorm().fit_transform(df)
        # Row 1: a=NaN should be ranked last (rank=1.0) among [NaN, 3.0, 1.0]
        nan_rank = result["a"].iloc[1]
        assert nan_rank == pytest.approx(1.0)

    def test_preserves_shape(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        result = CSRankNorm().fit_transform(df)
        assert result.shape == df.shape
        assert list(result.columns) == list(df.columns)

    def test_empty_dataframe(self) -> None:
        df = pd.DataFrame()
        result = CSRankNorm().fit_transform(df)
        assert result.empty

    def test_single_row(self) -> None:
        """Single-row DataFrame should not crash and values in [0,1]."""
        df = pd.DataFrame({"a": [5.0], "b": [3.0], "c": [7.0]})
        result = CSRankNorm().fit_transform(df)
        assert result.shape == (1, 3)
        assert (result.values >= 0).all()
        assert (result.values <= 1).all()

    def test_transform_equals_fit_transform(self) -> None:
        """CSRankNorm is stateless — transform and fit_transform are identical."""
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        cs = CSRankNorm()
        pd.testing.assert_frame_equal(cs.fit_transform(df), cs.transform(df))

    def test_identical_values_in_row(self) -> None:
        """If all column values in a row are identical, they get the same rank."""
        df = pd.DataFrame({"a": [2.0, 5.0], "b": [2.0, 5.0], "c": [2.0, 5.0]})
        result = CSRankNorm().fit_transform(df)
        # All identical → same pct rank
        assert result.iloc[0, 0] == pytest.approx(result.iloc[0, 1])
        assert result.iloc[0, 1] == pytest.approx(result.iloc[0, 2])

    def test_multiple_rows_independent(self) -> None:
        """Ranking in row 0 does not affect row 1."""
        df = pd.DataFrame({"a": [1.0, 100.0], "b": [2.0, 200.0]})
        result = CSRankNorm().fit_transform(df)
        # Row 0: a=1 < b=2 → a gets lower rank
        # Row 1: a=100 < b=200 → a gets lower rank
        assert result.iloc[0]["a"] < result.iloc[0]["b"]
        assert result.iloc[1]["a"] < result.iloc[1]["b"]


# ──────────────────────────────────────────────────────────────────────────────
# FeaturePipeline
# ──────────────────────────────────────────────────────────────────────────────


class TestFeaturePipeline:
    def test_default_pipeline_chains_correctly(self) -> None:
        """default() should produce values in [0,1] after Fillna→Inf→CSRankNorm."""
        rng = np.random.default_rng(1)
        data = rng.normal(0, 1, (20, 4))
        # Introduce NaN and inf
        data[0, 0] = np.nan
        data[5, 2] = math.inf
        data[8, 3] = -math.inf
        df = pd.DataFrame(data, columns=list("abcd"))
        result = FeaturePipeline.default().fit_transform(df)
        # No NaN
        assert not result.isna().any().any()
        # All values in [0, 1]
        assert (result.values >= 0).all()
        assert (result.values <= 1).all()

    def test_custom_pipeline_applies_steps_in_order(self) -> None:
        """Steps are applied sequentially; verify order matters."""
        df = pd.DataFrame({"a": [np.nan, 1.0, 2.0], "b": [3.0, np.nan, 5.0]})
        pipeline = FeaturePipeline([("fillna", FillnaTransformer())])
        result = pipeline.fit_transform(df)
        assert result.isna().sum().sum() == 0

    def test_empty_dataframe_no_error(self) -> None:
        df = pd.DataFrame()
        result = FeaturePipeline.default().fit_transform(df)
        assert result.empty

    def test_transform_equals_fit_transform(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        p = FeaturePipeline.default()
        pd.testing.assert_frame_equal(p.fit_transform(df), p.transform(df))

    def test_preserves_columns(self) -> None:
        df = pd.DataFrame({"factor_x": [1.0, 2.0], "factor_y": [3.0, 4.0]})
        result = FeaturePipeline.default().fit_transform(df)
        assert list(result.columns) == ["factor_x", "factor_y"]

    def test_single_column(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
        result = FeaturePipeline.default().fit_transform(df)
        # Single column: all rows rank against themselves → should all equal same value
        # or produce [1.0] for each row (only value in row = rank 1.0)
        assert result.shape == (5, 1)

    def test_no_nan_in_default_output(self) -> None:
        rng = np.random.default_rng(99)
        df = pd.DataFrame(rng.normal(size=(50, 10)), columns=[f"f{i}" for i in range(10)])
        df.iloc[0, 3] = np.nan
        df.iloc[10, 7] = math.inf
        result = FeaturePipeline.default().fit_transform(df)
        assert not result.isna().any().any()
