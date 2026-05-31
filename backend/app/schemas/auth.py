"""Auth request/response schemas."""

from pydantic import BaseModel


class Token(BaseModel):
    """JWT token response."""

    access_token: str
    token_type: str = "bearer"


class TokenPayload(BaseModel):
    """Decoded JWT payload."""

    sub: str | None = None


class UserLogin(BaseModel):
    """User login request."""

    username: str
    password: str


class UserCreate(BaseModel):
    """User registration request."""

    username: str
    password: str


class UserOut(BaseModel):
    """User public response."""

    id: int
    username: str

    model_config = {"from_attributes": True}
