"""Tests for AlphaResearchPipeline — connecting alpha_research to backtest."""
import numpy as np
import pandas as pd
import pytest

from app.alpha_research.pipeline import AlphaResearchPipeline, PipelineConfig
from app.alpha_research.trajectory import (
    BacktestMetrics, FactorSpec, RoundPhase, StrategyTrajectory,
)


def _sample_bars(n: int = 300, seed: int = 0) -> pd.DataFrame:
    np.random.seed(seed)
    closes = 100 * np.cumprod(1 + np.random.randn(n) * 0.02)
    import pandas as _pd
    dates = _pd.bdate_range("2023-01-01", periods=n).strftime("%Y-%m-%d").tolist()
    return pd.DataFrame({
        "date":   dates,
        "open":   closes * 0.999,
        "high":   closes * 1.01,
        "low":    closes * 0.99,
        "close":  closes,
        "volume": np.random.randint(1_000_000, 5_000_000, n).astype(float),
        "amount": closes * np.random.randint(1_000_000, 5_000_000, n),
    })


def _make_trajectory(rank_ic: float = 0.05, seed: int = 0) -> StrategyTrajectory:
    traj_id = StrategyTrajectory.make_id("0", 0, RoundPhase.ORIGINAL)
    factor_code = (
        "def compute(bars):\n"
        "    close = bars['close'].astype(float)\n"
        "    return close / close.shift(20) - 1\n"
    )
    return StrategyTrajectory(
        trajectory_id = traj_id,
        direction_id  = "0",
        round_idx     = 0,
        phase         = RoundPhase.ORIGINAL,
        hypothesis    = "Momentum predicts returns",
        factors       = [
            FactorSpec(
                name        = f"test_momentum_{seed}",
                description = "Test momentum factor",
                hypothesis  = "Momentum",
                code        = factor_code,
                expression  = "close/close.shift(20)-1",
            )
        ],
        metrics = BacktestMetrics(rank_ic=rank_ic, ic_ir=0.4, n_dates=30),
    )


class TestPipeline:
    def setup_method(self):
        self.bars_dict = {
            f"SYM{i:03d}": _sample_bars(seed=i)
            for i in range(10)
        }
        # bars span 2023-01-02 ~ 2024-02-23 (300 bdays)
        self.cfg = PipelineConfig(
            min_rank_ic     = 0.01,
            train_end_date  = "2023-10-01",   # train on first ~200 days
            backtest_start  = "2023-10-01",   # backtest on last ~100 days
            backtest_end    = "2024-02-23",
            initial_capital = 100_000,
            top_n           = 3,
            merge_with_builtins = True,
        )

    def test_screen_and_register_passes_threshold(self):
        pipeline = AlphaResearchPipeline(self.cfg, self.bars_dict)
        traj = _make_trajectory(rank_ic=0.05)
        registered = pipeline._screen_and_register([traj])
        assert "test_momentum_0" in registered

    def test_screen_rejects_below_threshold(self):
        pipeline = AlphaResearchPipeline(self.cfg, self.bars_dict)
        traj = _make_trajectory(rank_ic=0.005)   # below min_rank_ic=0.01
        registered = pipeline._screen_and_register([traj])
        assert len(registered) == 0

    def test_factor_registered_into_factor_store(self):
        pipeline = AlphaResearchPipeline(self.cfg, self.bars_dict)
        traj = _make_trajectory(rank_ic=0.05, seed=1)
        pipeline._screen_and_register([traj])
        names = [f["name"] for f in pipeline._factor_store.list_factors()]
        assert "test_momentum_1" in names

    def test_build_factor_list_includes_builtins(self):
        pipeline = AlphaResearchPipeline(self.cfg, self.bars_dict)
        traj = _make_trajectory(rank_ic=0.05, seed=2)
        new_factors = pipeline._screen_and_register([traj])
        all_factors = pipeline._build_factor_list(new_factors)
        # When Qlib is ready, factor list uses Alpha158 (KMID, ROC5, etc.)
        # When Qlib is not ready, falls back to FactorStore built-ins (momentum_20d, etc.)
        assert len(all_factors) > 0
        # The new LLM factor should always be included
        assert "test_momentum_2" in all_factors

    def test_code_to_callable_valid(self):
        pipeline = AlphaResearchPipeline(self.cfg, self.bars_dict)
        code = (
            "def compute(bars):\n"
            "    return bars['close'].astype(float).pct_change(5)\n"
        )
        fn = pipeline._code_to_callable(code, "test_factor")
        assert fn is not None
        bars = _sample_bars()
        result = fn(bars)
        assert isinstance(result, pd.Series)

    def test_code_to_callable_invalid_rejected(self):
        pipeline = AlphaResearchPipeline(self.cfg, self.bars_dict)
        # Missing compute function
        fn = pipeline._code_to_callable("x = 1 + 1", "bad_factor")
        assert fn is None

    def test_objective_score_formula(self):
        pipeline = AlphaResearchPipeline(self.cfg, self.bars_dict)
        metrics = {"sharpe_ratio": 1.5, "annualized_return": 0.3, "max_drawdown": -0.15}
        score = pipeline._objective(metrics)
        # 1.5 + 0.5*0.3 - 2.0*0.15 = 1.5 + 0.15 - 0.3 = 1.35
        assert abs(score - 1.35) < 1e-6

    @pytest.mark.asyncio
    async def test_run_end_to_end(self):
        """Full pipeline with fallback factors (no LLM needed)."""
        pipeline = AlphaResearchPipeline(self.cfg, self.bars_dict)
        traj = _make_trajectory(rank_ic=0.04)
        result = await pipeline.run([traj])

        assert result.experiment_id
        assert len(result.factor_names) > 0
        assert isinstance(result.backtest_metrics, dict)
        assert isinstance(result.objective_score, float)
        # Backtest should produce at minimum the metric keys
        assert "sharpe_ratio" in result.backtest_metrics
        assert "max_drawdown" in result.backtest_metrics
