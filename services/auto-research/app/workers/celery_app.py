"""Celery application configuration for Auto-Research workers.

This module initializes the Celery app used for asynchronous factor
mining, model training, and strategy generation tasks.

References:
    - Celery documentation: https://docs.celeryq.dev/
"""

from __future__ import annotations

from celery import Celery

from app.config import settings

celery_app = Celery(
    "auto_research",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=[
        "app.workers.factor_miner",
        "app.workers.model_trainer",
        "app.workers.strategy_generator",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600 * 6,  # 6 hours hard limit
    worker_prefetch_multiplier=1,
)
