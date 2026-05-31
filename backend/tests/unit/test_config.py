"""Unit tests for configuration loading."""

from app.config import Settings


class TestConfig:
    """Tests for app.config.Settings."""

    def test_default_values(self) -> None:
        """Settings load successfully and have expected fixed fields."""
        s = Settings()
        assert s.app_name == "AlphaForge Backend"
        assert s.algorithm == "HS256"
        assert s.access_token_expire_minutes == 30
        assert s.mongodb_db_name == "alphaforge"
        # mongodb_url / debug / log_level may be overridden by .env

    def test_override_via_kwargs(self) -> None:
        """Settings should accept overrides via kwargs."""
        s = Settings(debug=True, log_level="DEBUG", mongodb_db_name="testdb")
        assert s.debug is True
        assert s.log_level == "DEBUG"
        assert s.mongodb_db_name == "testdb"
