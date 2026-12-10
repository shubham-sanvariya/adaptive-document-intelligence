from unittest.mock import MagicMock, patch

import httpx


from app.core.config import settings
from app.models import Document, DocumentChunk
from app.services.errors import OllamaUnavailableError


DIM = 768


def _unit(index: int) -> list[float]:
    v = [0.0] * DIM
    v[index] = 1.0
    return v


def _make_document_with_chunks(db_session, chunks):
    doc = Document(title="Ask test doc", content="...")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    created = []
    for chunk_index, content, embedding in chunks:
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=chunk_index,
            content=content,
            embedding=embedding,
        )
        db_session.add(chunk)
        created.append(chunk)
    db_session.commit()
    for c in created:
        db_session.refresh(c)
    return doc, created


def _mock_generation_response(content: str) -> MagicMock:
    return MagicMock(
        status_code=200,
        json=MagicMock(return_value={
            "message": {"role": "assistant", "content": content}
        }),
        raise_for_status=MagicMock(return_value=None),
    )


# ---------------------------------------------------------------------------
# Existing: happy path
# ---------------------------------------------------------------------------

def test_ask_returns_answer_and_sources(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Employees get 20 days of annual leave.", _unit(0)),
        (1, "Requests go through the HR portal.", _unit(1)),
    ])

    answer_text = (
        f"Employees receive 20 days of annual leave "
        f"[document_id={doc.id}, chunk_index=0]."
    )

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=_mock_generation_response(answer_text),
    ):
        response = client.post(
            "/ask",
            json={"question": "How much leave?", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "How much leave?"
    assert body["answer"] == answer_text
    assert len(body["sources"]) == 2
    source_ids = {s["chunk_id"] for s in body["sources"]}
    assert source_ids == {c.id for c in chunks}

    # Test A — valid citation
    cv = body["citation_validation"]
    assert cv["has_citations"] is True
    assert cv["all_valid"] is True
    assert cv["invalid_citations"] == []
# ---------------------------------------------------------------------------
# New: invalid citation
# ---------------------------------------------------------------------------

def test_ask_reports_invalid_citation(client, db_session):
    doc, _ = _make_document_with_chunks(db_session, [
        (0, "Real content.", _unit(0)),
    ])

    answer_text = (
        "Claim citing real source "
        f"[document_id={doc.id}, chunk_index=0]. "
        "Claim citing fake source [document_id=999, chunk_index=99]."
    )

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=_mock_generation_response(answer_text),
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    assert response.status_code == 200
    cv = response.json()["citation_validation"]
    assert cv["has_citations"] is True
    assert cv["all_valid"] is False
    assert cv["invalid_citations"] == [
        {"document_id": 999, "chunk_index": 99}
    ]


# ---------------------------------------------------------------------------
# New: no citations at all
# ---------------------------------------------------------------------------

def test_ask_reports_no_citations(client, db_session):
    _make_document_with_chunks(db_session, [
        (0, "Some content.", _unit(0)),
    ])

    answer_text = "The documents contain some relevant information."

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=_mock_generation_response(answer_text),
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == answer_text

    # Test C — no citations produced.
    cv = body["citation_validation"]
    assert cv["has_citations"] is False
    assert cv["invalid_citations"] == []
    assert cv["all_valid"] is True   # matches CitationReport.all_valid = not invalid
    _make_document_with_chunks(db_session, [
        (0, "Some content.", _unit(0)),
    ])

    answer_text = "The answer without any citation."

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=_mock_generation_response(answer_text),
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    assert response.status_code == 200
    cv = response.json()["citation_validation"]
    assert cv["has_citations"] is False
    assert cv["all_valid"] is True    # vacuous — nothing to invalidate
    assert cv["invalid_citations"] == []


# ---------------------------------------------------------------------------
# Existing: empty retrieval
# ---------------------------------------------------------------------------

def test_ask_empty_retrieval_returns_controlled_response(client):
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        response = client.post("/ask", json={"question": "Anything?", "limit": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "Anything?"
    assert body["sources"] == []
    assert body["answer"]

    cv = body["citation_validation"]
    assert cv["has_citations"] is False
    assert cv["all_valid"] is True
    assert cv["invalid_citations"] == []


# ---------------------------------------------------------------------------
# Existing: validation
# ---------------------------------------------------------------------------

def test_ask_missing_question_returns_422(client):
    assert client.post("/ask", json={"limit": 5}).status_code == 422


def test_ask_empty_question_returns_422(client):
    assert client.post("/ask", json={"question": "", "limit": 5}).status_code == 422


def test_ask_invalid_limit_low_returns_422(client):
    assert client.post("/ask", json={"question": "x", "limit": 0}).status_code == 422


def test_ask_invalid_limit_high_returns_422(client):
    assert client.post("/ask", json={"question": "x", "limit": 51}).status_code == 422


# ---------------------------------------------------------------------------
# Existing: generation contract
# ---------------------------------------------------------------------------

def test_ask_passes_question_and_context_to_generation(client, db_session):
    _make_document_with_chunks(db_session, [
        (0, "Some retrievable content.", _unit(0)),
    ])

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=_mock_generation_response("ok"),
    ) as mock:
        response = client.post(
            "/ask", json={"question": "What is retrievable?", "limit": 5},
        )

    assert response.status_code == 200
    _, kwargs = mock.call_args
    messages = kwargs["json"]["messages"]
    user_content = next(m["content"] for m in messages if m["role"] == "user")
    assert "What is retrievable?" in user_content
    assert "Some retrievable content." in user_content


def test_ask_skips_generation_when_no_chunks(client):
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
    ) as mock_post:
        response = client.post("/ask", json={"question": "anything", "limit": 5})

    assert response.status_code == 200
    mock_post.assert_not_called()


# ---------------------------------------------------------------------------
# Existing: sources ground truth
# ---------------------------------------------------------------------------

def test_ask_sources_match_retrieved_chunks(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Chunk zero.", _unit(0)),
        (1, "Chunk one.", _unit(1)),
        (2, "Chunk two.", _unit(2)),
    ])

    fake_content = "Answer citing [document_id=999, chunk_index=99]."
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=_mock_generation_response(fake_content),
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    assert response.status_code == 200
    body = response.json()

    # Sources are the real chunks — not the fabricated citation.
    real_chunk_ids = {c.id for c in chunks}
    returned_ids = {s["chunk_id"] for s in body["sources"]}
    assert returned_ids == real_chunk_ids

    # The fabricated identifiers must not appear in the sources list.
    assert all(
        (s["document_id"], s["chunk_index"]) != (999, 99)
        for s in body["sources"]
    )

    # Test B — the fabricated citation is reported as invalid.
    cv = body["citation_validation"]
    assert cv["has_citations"] is True
    assert cv["all_valid"] is False
    assert cv["invalid_citations"] == [
        {"document_id": 999, "chunk_index": 99}
    ]

def test_ask_whitespace_only_question_returns_422(client):
    response = client.post("/ask", json={"question": "   \n\t ", "limit": 5})
    assert response.status_code == 422


def test_ask_strips_surrounding_whitespace(client, db_session):
    doc, _ = _make_document_with_chunks(db_session, [
        (0, "Some content.", _unit(0)),
    ])

    answer_text = "Answer."

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ) as mock_embed, patch(
        "app.services.generation.httpx.post",
        return_value=_mock_generation_response(answer_text),
    ):
        response = client.post(
            "/ask",
            json={"question": "  What is leave?  ", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    # The endpoint received the stripped question and echoed it back.
    assert body["question"] == "What is leave?"
    # And the stripped value reached the embedding service.
    mock_embed.assert_called_once_with(
        "What is leave?",
        model=settings.EMBEDDING_MODEL,
    )

def test_ask_returns_503_when_embedding_service_unavailable(client):
    with patch(
        "app.services.retrieval.generate_embedding",
        side_effect=OllamaUnavailableError("embedding service down"),
    ):
        response = client.post("/ask", json={"question": "anything"})

    assert response.status_code == 503
    assert "embedding service" in response.json()["detail"].lower()


def test_ask_returns_503_when_generation_service_unavailable(client, db_session):
    _make_document_with_chunks(db_session, [
        (0, "Some content.", _unit(0)),
    ])

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        side_effect=httpx.ConnectError("refused"),
    ):
        response = client.post("/ask", json={"question": "q"})

    assert response.status_code == 503
    assert "generation service" in response.json()["detail"].lower()


def test_ask_returns_502_when_generation_returns_bad_response(client, db_session):
    _make_document_with_chunks(db_session, [
        (0, "Some content.", _unit(0)),
    ])

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=MagicMock(
            raise_for_status=MagicMock(return_value=None),
            json=MagicMock(return_value={"unexpected": "shape"}),
        ),
    ):
        response = client.post("/ask", json={"question": "q"})

    assert response.status_code == 502
    assert "response shape" in response.json()["detail"].lower()