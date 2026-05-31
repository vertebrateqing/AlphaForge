"""FastAPI dependency injection for the application layer."""

from typing import Annotated

from fastapi import Depends

from app.api.deps import get_current_user
from app.schemas.auth import TokenPayload

CurrentUser = Annotated[TokenPayload, Depends(get_current_user)]
