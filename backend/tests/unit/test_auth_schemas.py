"""Unit tests for auth Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.schemas.auth import Token, UserCreate, UserLogin


class TestAuthSchemas:
    """Tests for auth-related Pydantic models."""

    def test_token_defaults(self) -> None:
        """Token should default token_type to 'bearer'."""
        t = Token(access_token="abc")
        assert t.token_type == "bearer"

    def test_user_login_valid(self) -> None:
        """UserLogin should accept valid username and password."""
        u = UserLogin(username="alice", password="secret")
        assert u.username == "alice"
        assert u.password == "secret"

    def test_user_create_valid(self) -> None:
        """UserCreate should accept valid username and password."""
        u = UserCreate(username="bob", password="password123")
        assert u.username == "bob"
        assert u.password == "password123"

    def test_user_login_missing_fields(self) -> None:
        """UserLogin should raise ValidationError on missing fields."""
        with pytest.raises(ValidationError):
            UserLogin(username="alice")
