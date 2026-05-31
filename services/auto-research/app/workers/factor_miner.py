"""Factor mining task (RD-Agent inspired).

This module implements the factor mining pipeline as an async Celery task.
Each step is a clearly defined function with docstrings.  The actual
ML/LLM logic is stubbed (print statements, simple heuristics) since this
is a framework — the architecture and data flow are the deliverables.

Pipeline Overview:
    1. Data ingestion from shared MongoDB
    2. Idea generation (template-based + optional LLM)
    3. Code generation for factor computation
    4. Quick IC analysis via Qlib
    5. Rank and filter top factors
    6. Store to artifact store, notify core service via Redis Pub/Sub

References:
    - RD-Agent (Microsoft, NeurIPS 2025): https://github.com/microsoft/RD-Agent
    - Qlib factor analysis: https://qlib.readthedocs.io/
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from app.config import settings
from app.core.artifact_store import ArtifactStore
from app.core.factor_ideas import FactorIdea, generate_ideas
from app.core.qlib_utils import QlibAdapter
from app.models.schemas import FactorMiningConfig, FactorMiningResult, FactorMiningStatus
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

# In-memory job store for demo purposes (replace with Redis/MongoDB in production)
_job_store: dict[str, FactorMiningStatus] = {}


@celery_app.task(bind=True, max_retries=3)
def mine_factors_task(self, config_dict: dict[str, Any]) -> dict[str, Any]:
    """Celery task wrapper for the factor mining pipeline.

    Args:
        config_dict: Serialized :class:`FactorMiningConfig` dictionary.

    Returns:
        Serialized :class:`FactorMiningResult` dictionary.
    """
    config = FactorMiningConfig(**config_dict)
    job_id = str(uuid.uuid4())
    logger.info("[FactorMining] Starting job %s", job_id)

    _update_status(job_id, status="running", progress_pct=5.0, current_step="data_ingestion")

    try:
        result = run_factor_mining_pipeline(job_id=job_id, config=config)
        _update_status(
            job_id,
            status="completed",
            progress_pct=100.0,
            current_step="done",
            result=result,
        )
        # Notify core service via Redis Pub/Sub (stub)
        _notify_core_service("factor_mining_completed", {"job_id": job_id})
        return result.model_dump()
    except Exception as exc:
        logger.exception("[FactorMining] Job %s failed: %s", job_id, exc)
        _update_status(
            job_id,
            status="failed",
            progress_pct=0.0,
            current_step="error",
            error_message=str(exc),
        )
        raise self.retry(exc=exc, countdown=60)


# ------------------------------------------------------------------
# Pipeline Steps
# ------------------------------------------------------------------

def run_factor_mining_pipeline(
    job_id: str, config: FactorMiningConfig
) -> FactorMiningResult:
    """Execute the full factor mining pipeline.

    Args:
        job_id: Unique job identifier.
        config: Factor mining configuration.

    Returns:
        :class:`FactorMiningResult` with mined factors and IC summary.
    """
    # Step 1: Data ingestion
    raw_data = step_1_data_ingestion(config)
    _update_status(job_id, progress_pct=15.0, current_step="idea_generation")

    # Step 2: Idea generation
    ideas = step_2_idea_generation(config)
    _update_status(job_id, progress_pct=30.0, current_step="code_generation")

    # Step 3: Code generation
    factor_codes = step_3_code_generation(ideas)
    _update_status(job_id, progress_pct=50.0, current_step="ic_analysis")

    # Step 4: Quick IC analysis
    ic_results = step_4_ic_analysis(raw_data, factor_codes)
    _update_status(job_id, progress_pct=75.0, current_step="rank_and_filter")

    # Step 5: Rank and filter
    top_factors = step_5_rank_and_filter(ic_results, config.max_factors)
    _update_status(job_id, progress_pct=90.0, current_step="store_artifacts")

    # Step 6: Store artifacts and notify
    artifact_uri = step_6_store_artifacts(job_id, top_factors)
    logger.info("[FactorMining] Job %s artifacts stored at %s", job_id, artifact_uri)

    return FactorMiningResult(
        job_id=job_id,
        status="completed",
        factors=top_factors,
        ic_summary={f["name"]: f.get("ic", 0.0) for f in top_factors},
    )


def step_1_data_ingestion(config: FactorMiningConfig) -> dict[str, Any]:
    """Pull A-share universe data from the shared MongoDB store.

    Stub: returns a placeholder dict with metadata.  In production this
    queries MongoDB ``daily_bars`` and ``instruments`` collections.
    """
    logger.info(
        "[Step 1] Ingesting data for universe=%s, range=%s to %s",
        config.universe or settings.default_universe,
        config.start_date,
        config.end_date,
    )
    # Simulate I/O latency
    time.sleep(0.1)
    return {
        "universe": config.universe or [settings.default_universe],
        "start_date": config.start_date,
        "end_date": config.end_date,
        "rows": 1_000_000,
        "source": "mongodb",
    }


def step_2_idea_generation(config: FactorMiningConfig) -> list[FactorIdea]:
    """Generate factor ideas from templates and (optionally) an LLM.

    Returns a list of :class:`FactorIdea` objects.
    """
    logger.info(
        "[Step 2] Generating ideas (LLM=%s, categories=%s)",
        config.use_llm,
        config.template_categories,
    )
    ideas = generate_ideas(
        categories=config.template_categories,
        max_ideas=config.max_factors,
        use_llm=config.use_llm,
    )
    return ideas


def step_3_code_generation(ideas: list[FactorIdea]) -> list[dict[str, Any]]:
    """Generate Python code stubs for each factor idea.

    Returns a list of dicts with ``name``, ``category``, ``code``, and
    ``expected_ic``.
    """
    logger.info("[Step 3] Generating factor code for %d ideas", len(ideas))
    factor_codes: list[dict[str, Any]] = []
    for idea in ideas:
        code = f"""def compute_{idea.name}(bars: pd.DataFrame) -> pd.Series:
    \"\"\"{idea.description}\"\"\"
    return {idea.formula_stub}
"""
        factor_codes.append(
            {
                "name": idea.name,
                "category": idea.category,
                "code": code,
                "expected_ic": idea.expected_ic,
            }
        )
    return factor_codes


def step_4_ic_analysis(
    raw_data: dict[str, Any], factor_codes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Run quick Information Coefficient (IC) analysis on generated factors.

    Stub: assigns random IC values near the expected IC.  In production
    this uses Qlib's ``IC`` analysis tools on historical data.
    """
    logger.info("[Step 4] Running IC analysis on %d factors", len(factor_codes))
    import random

    results = []
    for fc in factor_codes:
        # Simulate IC with noise around expected value
        expected = fc["expected_ic"]
        ic = expected + random.gauss(0, 0.005)
        results.append({**fc, "ic": round(ic, 4), "icir": round(ic / 0.02, 4)})
    return results


def step_5_rank_and_filter(
    ic_results: list[dict[str, Any]], max_factors: int
) -> list[dict[str, Any]]:
    """Rank factors by IC and keep the top-N.

    Args:
        ic_results: List of factor dicts with ``ic`` key.
        max_factors: Maximum number of factors to retain.

    Returns:
        Sorted list of top factors.
    """
    logger.info("[Step 5] Ranking %d factors, keeping top %d", len(ic_results), max_factors)
    sorted_results = sorted(ic_results, key=lambda x: abs(x.get("ic", 0.0)), reverse=True)
    return sorted_results[:max_factors]


def step_6_store_artifacts(job_id: str, top_factors: list[dict[str, Any]]) -> str:
    """Store factor definitions to the artifact store.

    Returns the artifact URI.
    """
    store = ArtifactStore()
    payload = json.dumps(top_factors, indent=2, ensure_ascii=False).encode("utf-8")
    key = store.generate_key(prefix="factors", extension="json")
    uri = store.upload(key=key, data=payload, content_type="application/json")
    return uri


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _update_status(
    job_id: str,
    status: str | None = None,
    progress_pct: float | None = None,
    current_step: str | None = None,
    result: FactorMiningResult | None = None,
    error_message: str | None = None,
) -> None:
    """Update in-memory job status."""
    existing = _job_store.get(job_id)
    if existing is None:
        existing = FactorMiningStatus(job_id=job_id, status="queued", progress_pct=0.0)
    if status is not None:
        existing.status = status  # type: ignore[assignment]
    if progress_pct is not None:
        existing.progress_pct = progress_pct
    if current_step is not None:
        existing.current_step = current_step
    if result is not None:
        existing.result = result
    if error_message is not None:
        existing.error_message = error_message
    _job_store[job_id] = existing


def get_status(job_id: str) -> FactorMiningStatus | None:
    """Retrieve the status of a factor mining job."""
    return _job_store.get(job_id)


def _notify_core_service(event: str, payload: dict[str, Any]) -> None:
    """Notify the core trading service via Redis Pub/Sub (stub).

    In production, this publishes to a Redis channel that the core
    service subscribes to.
    """
    try:
        import redis

        r = redis.from_url(settings.redis_url)
        r.publish("alphaforge:research:events", json.dumps({"event": event, **payload}))
        logger.info("Notified core service: %s", event)
    except Exception as exc:
        logger.debug("Redis notification stub failed: %s", exc)
