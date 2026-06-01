"""Feature preprocessing pipeline for alpha research.

Provides transformers that clean, normalise, and rank-normalise factor feature
matrices before LightGBM training and before scoring at selection time.

Pipeline: FillnaTransformer → ProcessInfTransformer → CSRankNorm

This mirrors QuantaAlpha's preprocessing approach: cross-sectional rank
normalisation (CSRankNorm) is more robust than z-score because rank is
invariant to monotone transformations, meaning outliers do not distort the
relative ordering used by gradient-boosted trees.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Individual transformers
# ──────────────────────────────────────────────────────────────────────────────


class FillnaTransformer:
    """Fill NaN values: forward-fill within each column, then fill remaining
    with the column median.

    Leading NaN values (not reachable by forward-fill) are filled with the
    column median computed over all finite values.  If the entire column is
    NaN, the column is filled with 0.0.
    """

    def __init__(self, method: str = "ffill") -> None:
        self.method = method

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if X.empty:
            return X.copy()
        result = X.copy()
        # Forward-fill within each column
        result = result.ffill()
        # Fill remaining NaN (e.g. leading values) with column median
        col_medians = result.median()
        # Replace any NaN medians (all-NaN column) with 0.0
        col_medians = col_medians.fillna(0.0)
        result = result.fillna(col_medians)
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit_transform(X)


class ProcessInfTransformer:
    """Replace ±inf with the column's max/min finite value.

    +inf → column maximum finite value (ignoring NaN).
    -inf → column minimum finite value (ignoring NaN).
    If there are no finite values in the column, inf is replaced with 0.0.
    """

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if X.empty:
            return X.copy()
        result = X.copy()
        for col in result.columns:
            series = result[col]
            finite_mask = np.isfinite(series)
            if finite_mask.any():
                col_max = float(series[finite_mask].max())
                col_min = float(series[finite_mask].min())
            else:
                col_max = 0.0
                col_min = 0.0
            result[col] = series.replace({np.inf: col_max, -np.inf: col_min})
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit_transform(X)


class WinsorizeTransformer:
    """MAD winsorization followed by z-score normalisation.

    For each column:
      1. Compute median M and MAD = median(|x - M|).
      2. Clip values to [M − n_mad·MAD, M + n_mad·MAD].
      3. Z-score the clipped series.

    NaN values in input are preserved as NaN in output.
    """

    def __init__(self, n_mad: float = 3.0) -> None:
        self.n_mad = n_mad

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if X.empty:
            return X.copy()
        result = X.copy()
        for col in result.columns:
            result[col] = _mad_winsorize_series(result[col], self.n_mad)
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit_transform(X)


class CSRankNorm:
    """Cross-sectional rank normalisation.

    For each row (i.e. each date), replaces raw factor values with the
    within-row percentile rank in [0, 1].  NaN values are ranked last
    (assigned rank 1.0 via na_option="bottom").

    This is a stateless transformer: fit_transform == transform.
    """

    def fit_transform(
        self,
        X: pd.DataFrame,
        symbol_col: str | None = None,
    ) -> pd.DataFrame:
        """Rank-normalise cross-sectionally.

        Args:
            X: DataFrame with index=date (or any row identifier) and
               columns=factor names.
            symbol_col: Unused parameter kept for API compatibility with the
               spec; grouping by (date, symbol) is handled by the caller
               building the matrix in the right shape.

        Returns:
            DataFrame of the same shape with values in [0, 1].
        """
        if X.empty:
            return X.copy()

        # Rank each row across columns using pct=True so output ∈ [0, 1].
        # na_option="bottom" assigns rank 1.0 to NaN (worst possible rank).
        result = X.rank(axis=1, pct=True, na_option="bottom")
        return result

    def transform(self, X: pd.DataFrame, symbol_col: str | None = None) -> pd.DataFrame:
        return self.fit_transform(X, symbol_col)


# ──────────────────────────────────────────────────────────────────────────────
# FeaturePipeline
# ──────────────────────────────────────────────────────────────────────────────


class FeaturePipeline:
    """Ordered preprocessing pipeline applied to a factor feature matrix.

    Each step is a (name, transformer) tuple where the transformer exposes
    fit_transform(X: pd.DataFrame) -> pd.DataFrame.

    Example::

        pipeline = FeaturePipeline.default()
        X_clean  = pipeline.fit_transform(X_raw)
    """

    def __init__(self, steps: list[tuple[str, Any]]) -> None:
        self.steps = steps

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply all steps sequentially and return the result."""
        result = X
        for _name, transformer in self.steps:
            result = transformer.fit_transform(result)
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply all steps sequentially (same as fit_transform for stateless pipeline)."""
        result = X
        for _name, transformer in self.steps:
            result = transformer.transform(result)
        return result

    @classmethod
    def default(cls) -> "FeaturePipeline":
        """Standard pipeline: FillnaTransformer → ProcessInfTransformer → CSRankNorm."""
        return cls([
            ("fillna",  FillnaTransformer()),
            ("inf",     ProcessInfTransformer()),
            ("cs_rank", CSRankNorm()),
        ])


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────


def _mad_winsorize_series(series: pd.Series, n_mad: float = 3.0) -> pd.Series:
    """Apply MAD winsorization then z-score normalisation to a Series.

    Replicates the logic in factor_store._mad_winsorize but as a plain
    function that operates on a Series (not in-place on a DataFrame column).
    """
    valid = series.dropna()
    if len(valid) < 5:
        return series

    median = float(valid.median())
    mad = float((valid - median).abs().median())

    if mad < 1e-10:
        std = float(valid.std())
        if std < 1e-10:
            return pd.Series(0.0, index=series.index)
        return (series - median) / std

    lower = median - n_mad * mad
    upper = median + n_mad * mad
    clipped = series.clip(lower=lower, upper=upper)

    mu = float(clipped.mean())
    std = float(clipped.std())
    if std < 1e-10:
        return pd.Series(0.0, index=series.index)

    return (clipped - mu) / std
