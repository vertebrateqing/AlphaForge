"""AlphaResearch: evolutionary factor discovery using LLM + IC evaluation."""
from app.alpha_research.trajectory import (
    StrategyTrajectory, TrajectoryPool, FactorSpec, BacktestMetrics, RoundPhase,
)
from app.alpha_research.factor_coder import FactorCoder
from app.alpha_research.evaluator import FactorEvaluator
from app.alpha_research.feedback import FeedbackGenerator
from app.alpha_research.runner import AlphaResearchRunner, RunnerConfig
from app.alpha_research.preprocessor import FeaturePipeline, CSRankNorm
from app.alpha_research.topk_dropout import TopkDropoutSelector, TopkDropoutConfig

__all__ = [
    "StrategyTrajectory", "TrajectoryPool", "FactorSpec", "BacktestMetrics", "RoundPhase",
    "FactorCoder", "FactorEvaluator", "FeedbackGenerator",
    "AlphaResearchRunner", "RunnerConfig",
    "FeaturePipeline", "CSRankNorm",
    "TopkDropoutSelector", "TopkDropoutConfig",
]