"""Auth endpoints."""

from fastapi import APIRouter, HTTPException, status

from app.schemas.auth import Token, UserCreate, UserLogin, UserOut

router = APIRouter()


@router.post("/login", response_model=Token)
def login(form_data: UserLogin) -> Token:
    """Authenticate user and return JWT."""
    # TODO: implement real auth logic
    if form_data.username == "admin" and form_data.password == "admin":
        return Token(access_token="fake-token")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Incorrect username or password",
    )


@router.post("/register", response_model=UserOut)
def register(user_in: UserCreate) -> UserOut:
    """Register a new user."""
    # TODO: implement real registration logic
    return UserOut(id=1, username=user_in.username)
