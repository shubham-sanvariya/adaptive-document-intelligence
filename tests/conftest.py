from unittest.mock import MagicMock
from urllib.parse import urlparse

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import Base, get_db
from app.main import app as fastapi_app
import app.models  # noqa: F401 — register models with Base.metadata


TEST_DB_NAME = "adaptive_documents_test"

FAKE_EMBEDDING = [0.1] * 768


@pytest.fixture(autouse=True)
def mock_embedding(monkeypatch):
    """Mock embedding generation across the test suite.

    Uses a MagicMock so tests can inspect call args/counts via
    `mock_embedding.call_args_list` if needed.
    """
    mock = MagicMock(return_value=FAKE_EMBEDDING)
    monkeypatch.setattr(
        "app.services.document_ingestion.generate_embedding",
        mock,
    )
    return mock


@pytest.fixture(scope="session")
def test_engine():
    """Create an engine only for the dedicated test database."""
    url = settings.TEST_DATABASE_URL

    if not url:
        pytest.fail(
            "TEST_DATABASE_URL is not configured. "
            "Set it in your .env file to point to "
            f"'{TEST_DB_NAME}'."
        )

    parsed_url = urlparse(url)
    db_name = parsed_url.path.lstrip("/")

    if db_name != TEST_DB_NAME:
        pytest.fail(
            f"Refusing to run tests against database '{db_name}'. "
            f"Expected '{TEST_DB_NAME}'."
        )

    engine = create_engine(url, pool_pre_ping=True)

    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture(scope="session")
def setup_test_db(test_engine):
    """Create the test schema once and remove it after the test session."""
    Base.metadata.create_all(bind=test_engine)

    yield

    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def db_session(test_engine, setup_test_db):
    """Provide a session whose changes are rolled back after each test."""
    connection = test_engine.connect()
    transaction = connection.begin()

    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    try:
        yield session
    finally:
        session.close()

        if transaction.is_active:
            transaction.rollback()

        connection.close()


@pytest.fixture
def client(db_session):
    """Provide a FastAPI test client using the isolated test session."""

    def override_get_db():
        yield db_session

    # Preserve any overrides that existed before this fixture.
    previous_overrides = fastapi_app.dependency_overrides.copy()

    fastapi_app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(fastapi_app) as test_client:
            yield test_client
    finally:
        fastapi_app.dependency_overrides.clear()
        fastapi_app.dependency_overrides.update(previous_overrides)