"""AlphaResearch → Backtest Pipeline.

Connects the two previously isolated systems:

  alpha_research (evolutionary factor discovery)
       ↓  FactorSpec.code → FactorStore.register()
  research/factor_store (unified factor registry)
       ↓  FactorStore.compute_batch() → feature matrix
  research/model_trainer (LightGBM training)
       ↓  experiment_id → StockScorer(mode="ml")
  selection/scorer + selector (monthly stock selection)
       ↓  pre-computed monthly selections
  backtest/engine (T+1 correct, stamp duty, price limits)
       ↓
  Dual validation: RankIC (fast) + Sharpe/MDD (full backtest)

Following QuantaAlpha's architecture:
  - IC/RankIC = quick filter inside evolution loop
  - Full backtest = final validation after IC screening
  - New factors merged with existing FactorStore built-ins
  - LightGBM trained on combined feature set
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.alpha_research.preprocessor import FeaturePipeline
from app.alpha_research.topk_dropout import TopkDropoutConfig, TopkDropoutSelector
from app.alpha_research.trajectory import BacktestMetrics, FactorSpec, StrategyTrajectory
from app.backtest.engine import BacktestConfig, BacktestEngine
from app.backtest.metrics import compute_metrics, fetch_benchmark_returns
from app.research.experiment_tracker import ExperimentTracker
from app.research.factor_store import FactorStore
from app.research.model_trainer import ModelTrainer
from app.research.qlib_factor_store import ALPHA158_FIELDS, QlibFactorStore
from app.schemas.selection import (
    FactorWeight,
    FilterConfig,
    ScoreConfig,
    SelectionConfig,
)
from app.selection.filter import StockFilter
from app.selection.scorer import StockScorer
from app.strategy.base import BaseStrategy, Signal
from app.strategy.registry import StrategyRegistry

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the full alpha-research → backtest pipeline."""

    # IC screening threshold: factors below this are not trained on
    min_rank_ic: float = 0.02

    # Model training
    model_type:      str   = "lightgbm"
    forward_days:    int   = 5
    train_end_date:  str   = "2025-06-01"   # train/test split boundary

    # Backtest window
    backtest_start:  str   = "2024-01-01"
    backtest_end:    str   = "2026-03-31"
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.0003
    stamp_duty_rate: float = 0.001
    slippage:        float = 0.001
    top_n:           int   = 10
    benchmark:       str   = "sh000300"

    # TopkDropout: max positions dropped per rebalance (turnover control)
    n_drop: int = 3

    # Whether to merge LLM factors with existing FactorStore built-ins
    merge_with_builtins: bool = True

    models_dir: str = "/tmp/alphaforge_pipeline_models"


@dataclass
class PipelineResult:
    """Dual-layer validation result."""

    experiment_id:   str
    factor_names:    list[str]          # factors used in training
    new_factor_names: list[str]         # factors discovered by alpha_research

    # Layer 1: IC screening
    ic_metrics:      BacktestMetrics

    # Layer 2: Full backtest
    backtest_metrics: dict[str, Any]

    # Combined score (mirrors loop_runner objective)
    objective_score: float = 0.0

    def summary(self) -> str:
        m = self.backtest_metrics
        return (
            f"RankIC={self.ic_metrics.rank_ic:.4f}  "
            f"Ann={m.get('annualized_return', 0):+.1%}  "
            f"MDD={m.get('max_drawdown', 0):.1%}  "
            f"Sharpe={m.get('sharpe_ratio', 0):.3f}  "
            f"IR={m.get('information_ratio', 0):.3f}  "
            f"Score={self.objective_score:.4f}"
        )


class AlphaResearchPipeline:
    """Connects alpha_research output to the full backtest validation chain.

    Usage:
        pipeline = AlphaResearchPipeline(cfg, bars_dict)
        result = await pipeline.run(trajectories)
    """

    def __init__(
        self,
        config: PipelineConfig,
        bars_dict: dict[str, pd.DataFrame],
    ) -> None:
        self.config    = config
        self.bars_dict = bars_dict

        # When merge_with_builtins is True, load the 16 legacy built-in factors
        # so they are available as fallback when Qlib data is not present.
        if config.merge_with_builtins:
            self._factor_store = FactorStore.with_builtins(db=None)
        else:
            self._factor_store = FactorStore(db=None)
        self._tracker      = ExperimentTracker(db=None)
        self._trainer      = ModelTrainer(
            self._tracker,
            self._factor_store,
            models_dir=config.models_dir,
        )
        self._filter = StockFilter()
        self._scorer = StockScorer(factor_store=self._factor_store)

        # Try Qlib first
        try:
            from app.config import settings
            self._qlib_factor_store: QlibFactorStore | None = QlibFactorStore(
                qlib_dir=settings.qlib_data_dir,
                fallback_factor_store=self._factor_store,
            )
        except Exception:
            self._qlib_factor_store = None

    # ── Public API ───────────────────────────────────────────────────────

    async def run(
        self,
        trajectories: list[StrategyTrajectory],
    ) -> PipelineResult:
        """Run full pipeline: register factors → train → backtest.

        Args:
            trajectories: Completed evolution trajectories from AlphaResearchRunner.

        Returns:
            PipelineResult with IC metrics and full backtest metrics.
        """
        # 1. Screen trajectories by IC and register their factors
        valid_factors = self._screen_and_register(trajectories)
        logger.info("Registered %d new factors from %d trajectories",
                    len(valid_factors), len(trajectories))

        # 2. Build final factor list (optionally merge with built-ins)
        all_factor_names = self._build_factor_list(valid_factors)
        logger.info("Training with %d factors: %s", len(all_factor_names), all_factor_names)

        # 3. Build cross-sectional panel training set across all symbols
        # Concatenate bars from multiple stocks so the model learns
        # cross-sectional patterns, not just time-series of one stock.
        # This mirrors QuantaAlpha's approach: train on MultiIndex (date, instrument).
        panel_bars = self._build_panel_bars(self.config.train_end_date)
        if panel_bars is None or panel_bars.empty:
            raise ValueError("No training data available after date filter")

        experiment_id = str(uuid.uuid4())
        await self._tracker.create_experiment(
            name=f"pipeline_{experiment_id[:8]}",
            model_type=self.config.model_type,
            hyperparams={},
            dataset_config={
                "factors":      all_factor_names,
                "train_end":    self.config.train_end_date,
                "forward_days": self.config.forward_days,
                "n_symbols":    len(self.bars_dict),
            },
        )

        # IC metrics from evaluator (already computed during evolution)
        ic_metrics = self._best_ic_metrics(trajectories)

        train_metrics = await self._train_model(
            experiment_id=experiment_id,
            all_factor_names=all_factor_names,
            panel_bars=panel_bars,
        )
        await self._tracker.log_metrics(experiment_id, train_metrics)
        if train_metrics.get("model_path"):
            await self._tracker.log_artifact(experiment_id, "model", train_metrics["model_path"])
        await self._tracker.update_status(experiment_id, "completed")

        logger.info("Model trained: IC=%.4f RankIC=%.4f",
                    train_metrics.get("ic", 0), train_metrics.get("rank_ic", 0))

        # 4. Pre-compute monthly selections using trained model
        monthly_selections = await self._compute_monthly_selections(
            experiment_id, all_factor_names
        )
        logger.info("Computed %d rebalance dates", len(monthly_selections))

        # 5. Run full backtest via BacktestEngine
        backtest_metrics = await self._run_backtest(monthly_selections)

        # 6. Compute objective score
        score = self._objective(backtest_metrics)

        return PipelineResult(
            experiment_id    = experiment_id,
            factor_names     = all_factor_names,
            new_factor_names = valid_factors,
            ic_metrics       = ic_metrics,
            backtest_metrics = backtest_metrics,
            objective_score  = score,
        )

    # ── Step 1: IC screening + FactorStore registration ──────────────────

    def _screen_and_register(
        self, trajectories: list[StrategyTrajectory]
    ) -> list[str]:
        """Register LLM-generated factors into FactorStore if IC passes threshold."""
        registered: list[str] = []

        for traj in trajectories:
            if not traj.metrics.is_valid():
                continue
            if traj.metrics.rank_ic < self.config.min_rank_ic:
                logger.debug(
                    "Skip trajectory %s: RankIC=%.4f < %.4f",
                    traj.trajectory_id, traj.metrics.rank_ic, self.config.min_rank_ic,
                )
                continue

            for spec in traj.factors:
                if not spec.code or not spec.name:
                    continue
                if spec.name in [f["name"] for f in self._factor_store.list_factors()]:
                    # Already registered (idempotent)
                    if spec.name not in registered:
                        registered.append(spec.name)
                    continue

                # Build a callable from the factor code string
                fn = self._code_to_callable(spec.code, spec.name)
                if fn is None:
                    continue

                self._factor_store.register(
                    name        = spec.name,
                    category    = "llm_generated",
                    compute_fn  = fn,
                    description = spec.description or spec.hypothesis,
                )
                registered.append(spec.name)
                logger.info("Registered factor: %s (RankIC=%.4f)", spec.name, traj.metrics.rank_ic)

        return list(dict.fromkeys(registered))   # deduplicate, preserve order

    def _code_to_callable(self, code: str, name: str) -> Any | None:
        """Compile factor code string into a callable (bars: pd.DataFrame) -> pd.Series."""
        ns: dict[str, Any] = {"pd": pd, "np": np}
        try:
            exec(code, ns)  # noqa: S102
            fn = ns.get("compute")
            if fn is None:
                logger.warning("No 'compute' function in factor %s", name)
                return None
            # Validate: wrap to match FactorStore's expected signature
            def _wrapped(bars: pd.DataFrame, **_: Any) -> pd.Series:
                return fn(bars)
            return _wrapped
        except Exception as exc:
            logger.warning("Failed to compile factor %s: %s", name, exc)
            return None

    # ── Step 2: Build factor list ─────────────────────────────────────────

    def _build_factor_list(self, new_factor_names: list[str]) -> list[str]:
        """Combine new LLM factors with Qlib Alpha158 or FactorStore built-ins."""
        if self._qlib_factor_store and self._qlib_factor_store.is_ready:
            # Use Alpha158 names + any LLM factors
            base = list(ALPHA158_FIELDS)
            extra = [n for n in new_factor_names if n not in base]
            return base + extra
        # Fallback: use whatever is in FactorStore + new
        if self.config.merge_with_builtins:
            all_names = [f["name"] for f in self._factor_store.list_factors()]
        else:
            all_names = new_factor_names or [f["name"] for f in self._factor_store.list_factors()]
        return all_names

    # ── Step 3a: Train model (Qlib LGBModel or sklearn fallback) ─────────

    async def _train_model(
        self,
        experiment_id: str,
        all_factor_names: list[str],
        panel_bars: pd.DataFrame,
    ) -> dict[str, Any]:
        """Train model: use Qlib LGBModel if available, else sklearn GBR.

        Attempts to instantiate ``QlibFactorStore`` / ``QlibModelTrainer``
        and train on Alpha158 features.  If Qlib data is not present, or any
        step raises, falls back silently to the existing ``ModelTrainer``.

        Args:
            experiment_id: Unique identifier passed to the underlying trainer.
            all_factor_names: Factor names used for the sklearn fallback path.
            panel_bars: Cross-sectional panel DataFrame for the fallback path.

        Returns:
            Metrics dict (ic, rank_ic, …, model_path).
        """
        try:
            from app.config import settings  # noqa: PLC0415
            from app.research.qlib_factor_store import QlibFactorStore  # noqa: PLC0415
            from app.research.qlib_model_trainer import QlibModelTrainer  # noqa: PLC0415

            qlib_fs = QlibFactorStore(qlib_dir=settings.qlib_data_dir)
            if qlib_fs.is_ready:
                trainer = QlibModelTrainer(
                    self._tracker,
                    qlib_fs,
                    models_dir=self.config.models_dir,
                )
                symbols = list(self.bars_dict.keys())
                return await trainer.train(
                    experiment_id=experiment_id,
                    instruments=symbols,
                    train_start=self.config.backtest_start,
                    train_end=self.config.train_end_date,
                    valid_start=self.config.train_end_date,
                    valid_end=self.config.backtest_end,
                    test_start=self.config.train_end_date,
                    test_end=self.config.backtest_end,
                )
        except Exception as exc:
            logger.warning("QlibModelTrainer failed, using fallback: %s", exc)

        # Fallback: existing ModelTrainer (sklearn GBR / LightGBM)
        return await self._trainer.train(
            experiment_id=experiment_id,
            model_type=self.config.model_type,
            factor_names=all_factor_names,
            bars_df=panel_bars,
            forward_days=self.config.forward_days,
        )

    # ── Step 3b: Build panel training dataset ────────────────────────────

    def _build_panel_bars(self, train_end: str) -> pd.DataFrame | None:
        """Concatenate bars from all symbols into one DataFrame for training.

        This follows QuantaAlpha's approach: train LightGBM on a cross-sectional
        panel (all stocks, all dates) rather than a single symbol, so the model
        learns what distinguishes good stocks from bad ones at any given time.

        The concatenated DataFrame has the same schema as single-symbol bars
        (date, open, high, low, close, volume, amount) so ModelTrainer.train()
        works without modification.
        """
        frames: list[pd.DataFrame] = []
        for sym, df in self.bars_dict.items():
            filtered = df[df["date"] <= train_end].reset_index(drop=True)
            if len(filtered) < 60:
                continue
            filtered = filtered.copy()
            filtered["_symbol"] = sym   # tag for debugging; ModelTrainer ignores it
            frames.append(filtered)

        if not frames:
            return None

        panel = pd.concat(frames, ignore_index=True)
        panel = panel.sort_values("date").reset_index(drop=True)
        return panel.drop(columns=["_symbol"], errors="ignore")

    # ── Step 3b: IC metrics from best trajectory ──────────────────────────

    def _best_ic_metrics(
        self, trajectories: list[StrategyTrajectory]
    ) -> BacktestMetrics:
        valid = [t for t in trajectories if t.metrics.is_valid()]
        if not valid:
            return BacktestMetrics()
        return max(valid, key=lambda t: t.metrics.rank_ic).metrics

    # ── Step 4: Monthly selections via StockScorer + StockFilter ─────────

    async def _compute_monthly_selections(
        self,
        experiment_id: str,
        factor_names: list[str],
    ) -> list[tuple[str, list[str]]]:
        """For each rebalance date, select top-N stocks using the trained model."""
        bc = self.config
        all_dates = sorted({
            d for df in self.bars_dict.values()
            for d in df["date"].astype(str).tolist()
            if bc.backtest_start <= d <= bc.backtest_end
        })

        rebalance_dates: list[str] = []
        prev_month = ""
        for d in all_dates:
            m = d[:7]
            if m != prev_month:
                rebalance_dates.append(d)
                prev_month = m

        filter_cfg = FilterConfig(
            min_price=5.0,
            min_turnover_million=3000.0,
            max_recent_return_5d=0.25,
        )
        score_cfg = ScoreConfig(
            mode="ml",
            experiment_id=experiment_id,
            hybrid_alpha=0.0,   # pure ML scoring
            factor_weights=[
                FactorWeight(name=n, weight=1.0, direction=1)
                for n in factor_names
            ],
        )

        # Inject trained model into scorer via custom predict function
        model_predict = self._make_model_predictor(experiment_id, factor_names)
        scorer = _ModelScorer(self._factor_store, model_predict, factor_names)

        # TopkDropout selector for turnover-controlled rebalancing
        topk_selector = TopkDropoutSelector(
            TopkDropoutConfig(topk=self.config.top_n, n_drop=self.config.n_drop)
        )

        selections: list[tuple[str, list[str]]] = []
        current_holdings: set[str] = set()

        for date_str in rebalance_dates:
            sub_bars = {
                s: df[df["date"] <= date_str].reset_index(drop=True)
                for s, df in self.bars_dict.items()
            }
            avail = [s for s, df in sub_bars.items() if len(df) >= 30]
            filtered = self._filter.filter(avail, sub_bars, filter_cfg)

            scores = scorer.score(filtered, sub_bars)
            new_holdings, _to_buy, _to_sell = topk_selector.select(
                scores, current_holdings, filtered
            )
            if new_holdings:
                selections.append((date_str, new_holdings))
            current_holdings = set(new_holdings)

        return selections

    def _make_model_predictor(
        self, experiment_id: str, factor_names: list[str]
    ) -> Any:
        """Return a function: (bars_df) -> float that uses the trained model."""
        import os, pickle as pkl
        model_path = os.path.join(self.config.models_dir, experiment_id, "model.pkl")
        if not os.path.exists(model_path):
            return None
        with open(model_path, "rb") as f:
            checkpoint = pkl.load(f)
        model = checkpoint["model"]
        feat_names = checkpoint.get("feature_names", factor_names)

        def predict(bars: pd.DataFrame) -> float:
            try:
                feat = self._factor_store.compute_batch(feat_names, bars, normalize=True)
                if feat.empty:
                    return 0.0
                last = feat.iloc[-1].fillna(0).values.reshape(1, -1)
                return float(model.predict(last)[0])
            except Exception:
                return 0.0

        return predict

    # ── Step 5: BacktestEngine ────────────────────────────────────────────

    async def _run_backtest(
        self,
        monthly_selections: list[tuple[str, list[str]]],
    ) -> dict[str, Any]:
        """Replay monthly selections through BacktestEngine (T+1, stamp duty, limits)."""
        if not monthly_selections:
            return {}

        selection_map = dict(monthly_selections)
        all_selected  = sorted({s for _, syms in monthly_selections for s in syms})
        subset_bars   = {s: self.bars_dict[s] for s in all_selected if s in self.bars_dict}
        if not subset_bars:
            return {}

        # Register ephemeral selection strategy
        class _SelectionStrategy(BaseStrategy):
            def __init__(self_inner) -> None:
                self_inner._current: list[str] = []
                self_inner._last_date = ""

            @property
            def name(self_inner) -> str:
                return "_ar_pipeline_strategy"

            def get_params(self_inner) -> dict[str, Any]:
                return {}

            def on_bar(self_inner, context: Any, bar: Any) -> Signal | None:
                sym      = bar["symbol"] if isinstance(bar, dict) else getattr(bar, "symbol", "")
                date_str = bar["date"]   if isinstance(bar, dict) else getattr(bar, "date", "")
                new_sel  = selection_map.get(date_str)
                if new_sel is not None and date_str != self_inner._last_date:
                    self_inner._current   = new_sel
                    self_inner._last_date = date_str
                if not self_inner._current:
                    return None
                w = 1.0 / max(len(self_inner._current), 1)
                pos = context.positions if hasattr(context, "positions") else {}
                if sym in self_inner._current and sym not in pos:
                    return Signal(symbol=sym, side="buy", weight=w)
                if sym not in self_inner._current and sym in pos:
                    return Signal(symbol=sym, side="sell", weight=w)
                return None

        registry = StrategyRegistry()
        try:
            registry.register(_SelectionStrategy, strategy_id="_ar_pipeline_strategy")
        except Exception:
            pass

        config = BacktestConfig(
            strategy_name    = "_ar_pipeline_strategy",
            universe         = list(subset_bars.keys()),
            start_date       = self.config.backtest_start,
            end_date         = self.config.backtest_end,
            initial_capital  = self.config.initial_capital,
            commission_rate  = self.config.commission_rate,
            stamp_duty_rate  = self.config.stamp_duty_rate,
            slippage         = self.config.slippage,
        )

        loop   = asyncio.get_event_loop()
        engine = BacktestEngine(subset_bars)
        result = await loop.run_in_executor(None, engine.run, config)

        # Add return_pct
        if result.daily_values:
            iv = result.daily_values[0]["value"]
            for dv in result.daily_values:
                dv["return_pct"] = round((dv["value"] / iv - 1) * 100, 4)

        # Fetch benchmark returns
        try:
            bench = await loop.run_in_executor(
                None,
                fetch_benchmark_returns,
                self.config.benchmark,
                self.config.backtest_start,
                self.config.backtest_end,
            )
        except Exception:
            bench = None

        metrics = compute_metrics(result.daily_values, result.trades, bench)
        metrics["total_trades"] = len(result.trades)
        return metrics

    # ── Objective score ───────────────────────────────────────────────────

    def _objective(self, metrics: dict[str, Any]) -> float:
        sharpe = metrics.get("sharpe_ratio", 0.0)
        ann    = metrics.get("annualized_return", 0.0)
        mdd    = metrics.get("max_drawdown", -1.0)
        return sharpe + 0.5 * ann - 2.0 * abs(mdd)


class _ModelScorer:
    """Minimal scorer that uses a pickled model's predict function."""

    def __init__(
        self,
        factor_store: FactorStore,
        predict_fn: Any,
        factor_names: list[str],
    ) -> None:
        self._factor_store = factor_store
        self._predict      = predict_fn
        self._factor_names = factor_names

    def score(
        self,
        universe: list[str],
        bars: dict[str, pd.DataFrame],
    ) -> dict[str, float]:
        raw: dict[str, float] = {}

        if self._predict is not None:
            for sym in universe:
                df = bars.get(sym)
                if df is not None and len(df) >= 30:
                    raw[sym] = self._predict(df)
        else:
            # Fallback: factor z-score
            for sym in universe:
                df = bars.get(sym)
                if df is None or len(df) < 30:
                    continue
                try:
                    feat = self._factor_store.compute_batch(self._factor_names, df)
                    if not feat.empty:
                        raw[sym] = float(feat.iloc[-1].mean())
                except Exception:
                    raw[sym] = 0.0

        if not raw:
            return {s: 0.0 for s in universe}

        vals = np.array(list(raw.values()))
        mu, sigma = float(np.mean(vals)), float(np.std(vals))
        return {
            s: float(np.clip((v - mu) / sigma if sigma > 1e-10 else 0.0, -3, 3))
            for s, v in raw.items()
        }
