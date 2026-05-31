"""Auth service stub."""

from typing import Any


class AuthService:
    """Authentication and authorization service."""

    async def authenticate(self, username: str, password: str) -> dict[str, Any] | None:
        """Authenticate a user."""
        return None

    async def register(self, username: str, password: str) -> dict[str, Any]:
        """Register a new user."""
        return {"id": 1, "username": username}
