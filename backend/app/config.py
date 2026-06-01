"""Application configuration via pydantic-settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """AlphaForge backend settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "AlphaForge Backend"
    debug: bool = False
    log_level: str = "INFO"

    # MongoDB
    mongodb_url: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "alphaforge"

    # PostgreSQL
    postgres_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/alphaforge"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Security / JWT
    secret_key: str = "change-me-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    # Celery
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # Data source tokens
    tushare_token: str = ""
    akshare_proxy: str = ""

    # LLM (Claude) — required for evolutionary factor discovery
    anthropic_api_key: str = ""

    # Research / ML
    models_dir: str = "/data/models"
    qlib_provider_uri: str = "/data/qlib"
    auto_research_max_workers: int = 4

    # Qlib
    qlib_data_dir: str = "~/.qlib/qlib_data/cn_data"
    qlib_region: str = "cn"
    qlib_factor_set: str = "alpha158"


settings = Settings()
