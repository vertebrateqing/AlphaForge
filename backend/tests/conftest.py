"""pytest fixtures and configuration."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.models.user import Base

# SQLite in-memory engine for PostgreSQL model tests
_test_engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_test_engine)


@pytest.fixture(scope="session", autouse=True)
def setup_test_db() -> None:
    """Create all tables in the in-memory SQLite database."""
    Base.metadata.create_all(bind=_test_engine)


@pytest.fixture
def db():
    """Yield a fresh SQLAlchemy session for each test."""
    session = TestSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client() -> TestClient:
    """Return a FastAPI TestClient."""
    return TestClient(app)
