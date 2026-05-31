"""Celery application configuration."""

from celery import Celery

from app.config import settings

celery_app: Celery = Celery(
    "alphaforge",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=[
        "app.tasks.data_tasks",
        "app.tasks.backtest_tasks",
        "app.tasks.research_tasks",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
)
