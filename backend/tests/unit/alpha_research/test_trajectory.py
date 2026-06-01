"""Tests for trajectory data structures."""
import time
import pytest
from app.alpha_research.trajectory import (
    BacktestMetrics, FactorSpec, RoundPhase,
    StrategyTrajectory, TrajectoryPool,
)


def _make_traj(direction="0", phase=RoundPhase.ORIGINAL, rank_ic=0.03):
    traj_id = StrategyTrajectory.make_id(direction, 0, phase)
    t = StrategyTrajectory(
        trajectory_id=traj_id,
        direction_id=direction,
        round_idx=0,
        phase=phase,
        hypothesis="Test hypothesis",
        factors=[FactorSpec(name="f1", description="d", hypothesis="h",
                            code="def compute(bars):\n    return bars['close']")],
        metrics=BacktestMetrics(rank_ic=rank_ic, n_dates=20),
    )
    return t


def test_trajectory_serialization():
    t = _make_traj()
    d = t.to_dict()
    t2 = StrategyTrajectory.from_dict(d)
    assert t2.trajectory_id == t.trajectory_id
    assert t2.phase == RoundPhase.ORIGINAL
    assert len(t2.factors) == 1


def test_trajectory_pool_add_and_get():
    pool = TrajectoryPool()
    t = _make_traj("0", RoundPhase.ORIGINAL, 0.04)
    pool.add(t)
    assert pool.get(t.trajectory_id) is not None
    assert len(pool.all_trajectories()) == 1


def test_pool_best_by_metric():
    pool = TrajectoryPool()
    pool.add(_make_traj("0", RoundPhase.ORIGINAL, 0.02))
    pool.add(_make_traj("1", RoundPhase.ORIGINAL, 0.07))
    pool.add(_make_traj("2", RoundPhase.ORIGINAL, 0.04))
    best = pool.best_by_metric(n=1)
    assert best[0].metrics.rank_ic == pytest.approx(0.07)


def test_pool_mutation_parent_selection():
    pool = TrajectoryPool()
    t = _make_traj("0", RoundPhase.ORIGINAL, 0.05)
    pool.add(t)
    parent = pool.select_mutation_parent("0")
    assert parent is not None
    assert parent.trajectory_id == t.trajectory_id


def test_pool_crossover_parent_selection():
    pool = TrajectoryPool()
    pool.add(_make_traj("0", RoundPhase.ORIGINAL, 0.04))
    pool.add(_make_traj("1", RoundPhase.ORIGINAL, 0.06))
    parents = pool.select_crossover_parents(n_parents=2, strategy="best")
    assert len(parents) == 2


def test_backtest_metrics_primary():
    m = BacktestMetrics(rank_ic=0.05, n_dates=15)
    assert m.primary == pytest.approx(0.05)
    assert m.is_valid()


def test_trajectory_summary():
    t = _make_traj()
    summary = t.summary()
    assert "Test hypothesis" in summary
    assert "ORIGINAL" in summary
