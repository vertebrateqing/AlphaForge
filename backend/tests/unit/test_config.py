"""Unit tests for configuration loading."""

from app.config import Settings


class TestConfig:
    """Tests for app.config.Settings."""

    def test_default_values(self) -> None:
        """Default values should be sensible."""
        s = Settings()
        assert s.app_name == "AlphaForge Backend"
        assert s.debug is False
        assert s.log_level == "INFO"
        assert s.mongodb_url == "mongodb://localhost:27017"
        assert s.mongodb_db_name == "alphaforge"
        assert s.algorithm == "HS256"
        assert s.access_token_expire_minutes == 30

    def test_override_via_kwargs(self) -> None:
        """Settings should accept overrides via kwargs."""
        s = Settings(debug=True, log_level="DEBUG", mongodb_db_name="testdb")
        assert s.debug is True
        assert s.log_level == "DEBUG"
        assert s.mongodb_db_name == "testdb"
