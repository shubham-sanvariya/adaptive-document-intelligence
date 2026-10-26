from datetime import datetime
from unittest.mock import patch
# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------
from sqlalchemy import select

from app.models import DocumentChunk
from app.services.errors import OllamaUnavailableError


def test_create_document_persists_chunks(client, db_session):
    # 1. Build a document with > 1000 characters so it splits into multiple chunks.
    long_content = "The quick brown fox jumps over the lazy dog. " * 50
    assert len(long_content) > 1000
    payload = {
        "title": "Long document",
        "content": long_content,
        "source": "pytest",
    }

    # 2. POST it.
    response = client.post("/documents", json=payload)
    assert response.status_code == 201
    body = response.json()
    document_id = body["id"]

    # 3. Fetch chunks belonging *only* to this new document.
    chunks = (
        db_session.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )
        .scalars()
        .all()
    )

    # 4. Multiple chunks exist.
    assert len(chunks) > 1

    # 5. Indices start at 0 and increase sequentially.
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    # 6. Every chunk references the new document.
    assert all(c.document_id == document_id for c in chunks)

def test_create_document_returns_201_with_saved_fields(client):
    payload = {
        "title": "Test document",
        "content": "This is the content of the test document.",
        "source": "pytest",
    }

    response = client.post("/documents", json=payload)

    assert response.status_code == 201
    body = response.json()
    assert isinstance(body["id"], int) and body["id"] > 0
    assert body["title"] == payload["title"]
    assert body["content"] == payload["content"]
    assert body["source"] == payload["source"]
    assert "created_at" in body


def test_create_document_without_source_defaults_to_none(client):
    response = client.post(
        "/documents",
        json={"title": "No source", "content": "Just content."},
    )

    assert response.status_code == 201
    assert response.json()["source"] is None


def test_create_document_created_at_is_timezone_aware_iso(client):
    response = client.post(
        "/documents",
        json={"title": "T", "content": "C"},
    )

    assert response.status_code == 201
    parsed = datetime.fromisoformat(response.json()["created_at"])
    assert parsed.tzinfo is not None


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def test_get_document_by_id_returns_saved_document(client):
    created = client.post(
        "/documents",
        json={"title": "Fetch me", "content": "Body"},
    ).json()

    response = client.get(f"/documents/{created['id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == created["id"]
    assert body["title"] == "Fetch me"
    assert body["content"] == "Body"


def test_get_missing_document_returns_404(client):
    response = client.get("/documents/999999")

    assert response.status_code == 404


def test_get_document_with_non_integer_id_returns_422(client):
    response = client.get("/documents/not-a-number")

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_create_document_missing_title_returns_422(client):
    response = client.post("/documents", json={"content": "no title"})

    assert response.status_code == 422
    locs = [err["loc"] for err in response.json()["detail"]]
    assert any("title" in loc for loc in locs)


def test_create_document_missing_content_returns_422(client):
    response = client.post("/documents", json={"title": "no content"})

    assert response.status_code == 422
    locs = [err["loc"] for err in response.json()["detail"]]
    assert any("content" in loc for loc in locs)


def test_create_document_empty_title_returns_422(client):
    response = client.post("/documents", json={"title": "", "content": "x"})

    assert response.status_code == 422


def test_create_document_empty_content_returns_422(client):
    response = client.post("/documents", json={"title": "x", "content": ""})

    assert response.status_code == 422


def test_create_document_title_too_long_returns_422(client):
    payload = {"title": "a" * 201, "content": "x"}

    response = client.post("/documents", json=payload)

    assert response.status_code == 422


def test_create_document_title_at_max_length_is_accepted(client):
    payload = {"title": "a" * 200, "content": "x"}

    response = client.post("/documents", json=payload)

    assert response.status_code == 201


def test_create_document_with_wrong_type_returns_422(client):
    response = client.post("/documents", json={"title": 123, "content": "x"})

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------

def test_list_documents_empty_returns_empty_list(client):
    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json() == []


def test_list_documents_default_returns_all_when_under_limit(client):
    for i in range(3):
        client.post("/documents", json={"title": f"D{i}", "content": "x"})

    response = client.get("/documents")

    assert response.status_code == 200
    assert len(response.json()) == 3


def test_list_documents_respects_limit(client):
    for i in range(25):
        client.post("/documents", json={"title": f"D{i}", "content": "x"})

    response = client.get("/documents?limit=10")

    assert response.status_code == 200
    assert len(response.json()) == 10


def test_list_documents_respects_skip(client):
    for i in range(25):
        client.post("/documents", json={"title": f"D{i}", "content": "x"})

    page1 = client.get("/documents?limit=10&skip=0").json()
    page2 = client.get("/documents?limit=10&skip=20").json()

    assert len(page1) == 10
    assert len(page2) == 5
    assert set(d["id"] for d in page1).isdisjoint(d["id"] for d in page2)


def test_list_documents_skip_beyond_total_returns_empty(client):
    for i in range(5):
        client.post("/documents", json={"title": f"D{i}", "content": "x"})

    response = client.get("/documents?skip=100")

    assert response.status_code == 200
    assert response.json() == []


def test_list_documents_invalid_limit_low_returns_422(client):
    response = client.get("/documents?limit=0")

    assert response.status_code == 422


def test_list_documents_invalid_limit_high_returns_422(client):
    response = client.get("/documents?limit=101")

    assert response.status_code == 422


def test_list_documents_invalid_skip_negative_returns_422(client):
    response = client.get("/documents?skip=-1")

    assert response.status_code == 422


def test_list_documents_ordered_newest_first(client):
    first = client.post("/documents", json={"title": "First", "content": "x"}).json()
    second = client.post("/documents", json={"title": "Second", "content": "x"}).json()

    body = client.get("/documents").json()

    assert [d["id"] for d in body] == [second["id"], first["id"]]

def test_create_document_returns_503_when_embedding_service_unavailable(client):
    with patch(
        "app.services.document_ingestion.generate_embedding",
        side_effect=OllamaUnavailableError("embedding service down"),
    ):
        response = client.post(
            "/documents",
            json={"title": "T", "content": "x"},
        )

    assert response.status_code == 503
    assert "embedding service" in response.json()["detail"].lower()