"""Pydantic settings for the Auto-Research service.

All configuration is loaded from environment variables (with sensible
defaults for local development).  In production, secrets are injected
via Docker secrets or a vault.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Auto-Research service configuration."""

    # Application
    app_name: str = Field(default="alphaforge-auto-research", alias="APP_NAME")
    app_version: str = Field(default="0.1.0", alias="APP_VERSION")
    debug: bool = Field(default=False, alias="DEBUG")

    # API
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8001, alias="API_PORT")
    api_prefix: str = Field(default="/research/v1", alias="API_PREFIX")

    # MongoDB (shared with core service)
    mongo_uri: str = Field(
        default="mongodb://localhost:27017/alphaforge", alias="MONGO_URI"
    )
    mongo_db_name: str = Field(default="alphaforge", alias="MONGO_DB_NAME")

    # Redis (message broker / cache)
    redis_url: str = Field(
        default="redis://localhost:6379/0", alias="REDIS_URL"
    )

    # Celery
    celery_broker_url: str = Field(
        default="redis://localhost:6379/1", alias="CELERY_BROKER_URL"
    )
    celery_result_backend: str = Field(
        default="redis://localhost:6379/2", alias="CELERY_RESULT_BACKEND"
    )

    # MinIO / S3 artifact store
    s3_endpoint: str = Field(default="http://localhost:9000", alias="S3_ENDPOINT")
    s3_access_key: str = Field(default="minioadmin", alias="S3_ACCESS_KEY")
    s3_secret_key: str = Field(default="minioadmin", alias="S3_SECRET_KEY")
    s3_bucket: str = Field(default="alphaforge-artifacts", alias="S3_BUCKET")
    s3_region: str = Field(default="us-east-1", alias="S3_REGION")

    # Qlib
    qlib_provider_uri: str = Field(
        default="/data/qlib/cn_data", alias="QLIB_PROVIDER_URI"
    )
    qlib_region: str = Field(default="cn", alias="QLIB_REGION")

    # Research defaults
    default_universe: str = Field(default="csi300", alias="DEFAULT_UNIVERSE")
    default_label_horizon: int = Field(default=5, alias="DEFAULT_LABEL_HORIZON")
    max_factors_per_job: int = Field(default=50, alias="MAX_FACTORS_PER_JOB")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
