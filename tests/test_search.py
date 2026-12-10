from unittest.mock import patch

import pytest
from app.core.config import settings

from app.services.errors import OllamaBadResponseError, OllamaUnavailableError


DIM = 768


def _unit(index: int) -> list[float]:
    v = [0.0] * DIM
    v[index] = 1.0
    return v


def _make_document_with_chunks(db_session, chunks: list[tuple[int, str, list[float]]]):
    """chunks: list of (chunk_index, content, embedding)"""
    from app.models import Document, DocumentChunk

    doc = Document(title="Search test doc", content="...")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    for chunk_index, content, embedding in chunks:
        db_session.add(DocumentChunk(
            document_id=doc.id,
            chunk_index=chunk_index,
            content=content,
            embedding=embedding,
        ))
    db_session.commit()
    return doc


# ---------------------------------------------------------------------------
# Successful search
# ---------------------------------------------------------------------------

def test_search_returns_matching_chunks(client, db_session):
    doc = _make_document_with_chunks(db_session, [
        (0, "Employees get 20 days of annual leave.", _unit(0)),
        (1, "Postgres stores the data.", _unit(1)),
    ])

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        response = client.post(
            "/search",
            json={"query": "how much vacation do employees get?", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "how much vacation do employees get?"
    assert len(body["results"]) == 2

    first, second = body["results"]

    # Shape of the first result
    assert first["document_id"] == doc.id
    assert first["chunk_index"] == 0
    assert first["content"] == "Employees get 20 days of annual leave."
    assert isinstance(first["distance"], float)

    # Distances are meaningful and ordered: identical chunk at ~0,
    # orthogonal chunk at ~1, and the first is strictly closer than the second.
    assert first["distance"] == pytest.approx(0.0, abs=1e-6)
    assert second["distance"] == pytest.approx(1.0, abs=1e-6)
    assert first["distance"] < second["distance"]

# ---------------------------------------------------------------------------
# Empty result set
# ---------------------------------------------------------------------------

def test_search_on_empty_db_returns_empty_results(client):
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        response = client.post(
            "/search",
            json={"query": "anything", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "anything"
    assert body["results"] == []


# ---------------------------------------------------------------------------
# Limit is respected
# ---------------------------------------------------------------------------

def test_search_respects_limit(client, db_session):
    _make_document_with_chunks(db_session, [
        (i, f"chunk {i}", _unit(i)) for i in range(10)
    ])

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        response = client.post(
            "/search",
            json={"query": "anything", "limit": 3},
        )

    assert response.status_code == 200
    assert len(response.json()["results"]) == 3


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------

def test_search_empty_query_returns_422(client):
    response = client.post("/search", json={"query": "", "limit": 5})
    assert response.status_code == 422


def test_search_missing_query_returns_422(client):
    response = client.post("/search", json={"limit": 5})
    assert response.status_code == 422


def test_search_limit_below_minimum_returns_422(client):
    response = client.post("/search", json={"query": "x", "limit": 0})
    assert response.status_code == 422


def test_search_limit_above_maximum_returns_422(client):
    response = client.post("/search", json={"query": "x", "limit": 51})
    assert response.status_code == 422

def test_search_whitespace_only_query_returns_422(client):
    response = client.post("/search", json={"query": "   \n\t ", "limit": 5})
    assert response.status_code == 422


def test_search_strips_surrounding_whitespace(client, db_session):
    _make_document_with_chunks(db_session, [
        (0, "Some content.", _unit(0)),
    ])

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ) as mock_embed:
        response = client.post(
            "/search",
            json={"query": "  What is content?  ", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    # The endpoint received the stripped query and echoed it back.
    assert body["query"] == "What is content?"
    # And the stripped value reached the embedding service.
    mock_embed.assert_called_once_with(
        "What is content?",
        model=settings.EMBEDDING_MODEL,
    )

def test_search_returns_503_when_ollama_unavailable(client):
    with patch(
        "app.services.retrieval.generate_embedding",
        side_effect=OllamaUnavailableError("embedding service down"),
    ):
        response = client.post("/search", json={"query": "anything"})

    assert response.status_code == 503
    assert "embedding service" in response.json()["detail"].lower()


def test_search_returns_502_when_ollama_returns_bad_response(client):
    with patch(
        "app.services.retrieval.generate_embedding",
        side_effect=OllamaBadResponseError("unexpected shape"),
    ):
        response = client.post("/search", json={"query": "anything"})

    assert response.status_code == 502
    assert "unexpected shape" in response.json()["detail"].lower()