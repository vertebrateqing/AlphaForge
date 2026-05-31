"""StockScorer: factor-based, ML-based, or hybrid scoring of stocks."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.selection import FactorWeight, ScoreConfig

logger = logging.getLogger(__name__)


class StockScorer:
    """Assign a composite float score to each stock.

    Higher score = more attractive.
    """

    def __init__(
        self,
        factor_store: Any,
        model_trainer: Any | None = None,
    ) -> None:
        self._factor_store = factor_store
        self._model_trainer = model_trainer

    def score(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
        config: ScoreConfig,
    ) -> dict[str, float]:
        """Return symbol -> score mapping.

        Args:
            universe: Symbols to score.
            bars: OHLCV data per symbol.
            config: ScoreConfig defining mode and factor weights.

        Returns:
            Dict of symbol -> float score (higher = better, clipped to [-3, 3]).
        """
        if not universe:
            return {}

        if config.mode == "factor":
            return self._factor_score(universe, bars, config)
        elif config.mode == "ml":
            return self._ml_score(universe, bars, config)
        else:  # hybrid
            return self._hybrid_score(universe, bars, config)

    # ------------------------------------------------------------------
    # Factor scoring
    # ------------------------------------------------------------------

    def _factor_score(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
        config: ScoreConfig,
    ) -> dict[str, float]:
        """Weighted z-score of factor values across the universe."""
        factor_weights = config.factor_weights
        if not factor_weights:
            # Use all built-in factors with equal weights
            all_factors = self._factor_store.list_factors()
            factor_weights = [
                FactorWeight(name=f["name"], weight=1.0, direction=1)
                for f in all_factors
            ]

        if not factor_weights:
            return {sym: 0.0 for sym in universe}

        total_weight = sum(fw.weight for fw in factor_weights) or 1.0

        # Compute per-factor raw values for all symbols
        composite: dict[str, float] = {sym: 0.0 for sym in universe}

        for fw in factor_weights:
            raw_values: dict[str, float] = {}
            for sym in universe:
                df = bars.get(sym)
                if df is None or df.empty:
                    continue
                try:
                    series = self._factor_store.compute(fw.name, df)
                    # Get last non-NaN value
                    valid = series.dropna()
                    if valid.empty:
                        continue
                    raw_values[sym] = float(valid.iloc[-1])
                except Exception as exc:
                    logger.debug("Factor %s failed for %s: %s", fw.name, sym, exc)

            if not raw_values:
                continue

            # Cross-sectional z-score
            symbols_with_val = list(raw_values.keys())
            vals = np.array([raw_values[s] for s in symbols_with_val], dtype=float)
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals))

            if std_val < 1e-10:
                # All equal → z-score is 0
                z_scores = {s: 0.0 for s in symbols_with_val}
            else:
                z_scores = {
                    s: float((raw_values[s] - mean_val) / std_val)
                    for s in symbols_with_val
                }

            # Apply direction and normalised weight
            norm_weight = fw.weight / total_weight
            for sym in symbols_with_val:
                composite[sym] += norm_weight * fw.direction * z_scores[sym]

        # Clip to [-3, 3]
        return {sym: float(np.clip(v, -3.0, 3.0)) for sym, v in composite.items()}

    # ------------------------------------------------------------------
    # ML scoring
    # ------------------------------------------------------------------

    def _ml_score(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
        config: ScoreConfig,
    ) -> dict[str, float]:
        """Load ML model predictions and use as scores."""
        if self._model_trainer is None or config.experiment_id is None:
            logger.warning("ML scorer: no model_trainer or experiment_id, falling back to factor mode")
            return self._factor_score(universe, bars, config)

        import asyncio

        raw: dict[str, float] = {}
        for sym in universe:
            df = bars.get(sym)
            if df is None or df.empty:
                continue
            try:
                loop = asyncio.get_event_loop()
                pred_df = loop.run_until_complete(
                    self._model_trainer.predict(config.experiment_id, df)
                )
                if not pred_df.empty and "score" in pred_df.columns:
                    raw[sym] = float(pred_df["score"].dropna().iloc[-1])
            except Exception as exc:
                logger.warning("ML predict failed for %s: %s", sym, exc)

        if not raw:
            return {sym: 0.0 for sym in universe}

        # Z-score and clip
        vals = np.array(list(raw.values()), dtype=float)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        result: dict[str, float] = {}
        for sym in universe:
            if sym in raw:
                z = (raw[sym] - mean_v) / (std_v if std_v > 1e-10 else 1.0)
                result[sym] = float(np.clip(z, -3.0, 3.0))
            else:
                result[sym] = 0.0
        return result

    # ------------------------------------------------------------------
    # Hybrid scoring
    # ------------------------------------------------------------------

    def _hybrid_score(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
        config: ScoreConfig,
    ) -> dict[str, float]:
        """Blend ML and factor scores: alpha * ml + (1-alpha) * factor."""
        alpha = config.hybrid_alpha
        factor_scores = self._factor_score(universe, bars, config)
        ml_scores = self._ml_score(universe, bars, config)

        result: dict[str, float] = {}
        for sym in universe:
            f = factor_scores.get(sym, 0.0)
            m = ml_scores.get(sym, 0.0)
            blended = alpha * m + (1.0 - alpha) * f
            result[sym] = float(np.clip(blended, -3.0, 3.0))
        return result
