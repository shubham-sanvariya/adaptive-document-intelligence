from unittest.mock import MagicMock, patch

import pytest

from app.models import Document, DocumentChunk


DIM = 768


def _unit(index: int) -> list[float]:
    v = [0.0] * DIM
    v[index] = 1.0
    return v


def _make_document_with_chunks(db_session, chunks):
    """chunks: list of (chunk_index, content, embedding)"""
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


# ---------------------------------------------------------------------------
# 1. Successful answer with sources
# ---------------------------------------------------------------------------

def test_ask_returns_answer_and_sources(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Employees get 20 days of annual leave.", _unit(0)),
        (1, "Requests go through the HR portal.", _unit(1)),
    ])

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=MagicMock(
            status_code=200,
            json=MagicMock(return_value={
                "message": {"role": "assistant", "content": "20 days."}
            }),
            raise_for_status=MagicMock(return_value=None),
        ),
    ):
        response = client.post(
            "/ask",
            json={"question": "How much leave?", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "How much leave?"
    assert body["answer"] == "20 days."
    assert len(body["sources"]) == 2

    source_ids = {s["chunk_id"] for s in body["sources"]}
    assert source_ids == {c.id for c in chunks}
    for s in body["sources"]:
        assert s["document_id"] == doc.id
        assert "content" in s


# ---------------------------------------------------------------------------
# 2. Empty retrieval results
# ---------------------------------------------------------------------------

def test_ask_empty_retrieval_returns_controlled_response(client):
    # No chunks in DB → retrieval returns empty.
    # Mock embedding so we don't need Ollama.
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        response = client.post(
            "/ask",
            json={"question": "Anything?", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "Anything?"
    assert body["sources"] == []
    # The answer should not be empty and should mention lack of info.
    assert body["answer"]
    assert "information" in body["answer"].lower() or "don't" in body["answer"].lower()


# ---------------------------------------------------------------------------
# 3. Missing question returns 422
# ---------------------------------------------------------------------------

def test_ask_missing_question_returns_422(client):
    response = client.post("/ask", json={"limit": 5})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# 4. Empty question returns 422
# ---------------------------------------------------------------------------

def test_ask_empty_question_returns_422(client):
    response = client.post("/ask", json={"question": "", "limit": 5})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# 5. Invalid limit returns 422
# ---------------------------------------------------------------------------

def test_ask_invalid_limit_low_returns_422(client):
    response = client.post("/ask", json={"question": "x", "limit": 0})
    assert response.status_code == 422


def test_ask_invalid_limit_high_returns_422(client):
    response = client.post("/ask", json={"question": "x", "limit": 51})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# 6. Question and context reach the generation service
# ---------------------------------------------------------------------------

def test_ask_passes_question_and_context_to_generation(client, db_session):
    _make_document_with_chunks(db_session, [
        (0, "Some retrievable content.", _unit(0)),
    ])

    mock_post = MagicMock(
        status_code=200,
        json=MagicMock(return_value={
            "message": {"role": "assistant", "content": "ok"}
        }),
        raise_for_status=MagicMock(return_value=None),
    )

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=mock_post,
    ) as mock:
        response = client.post(
            "/ask",
            json={"question": "What is retrievable?", "limit": 5},
        )

    assert response.status_code == 200
    _, kwargs = mock.call_args
    messages = kwargs["json"]["messages"]
    user_content = next(m["content"] for m in messages if m["role"] == "user")
    assert "What is retrievable?" in user_content
    assert "Some retrievable content." in user_content


# ---------------------------------------------------------------------------
# 7. No generation call when retrieval returns no chunks
# ---------------------------------------------------------------------------

def test_ask_skips_generation_when_no_chunks(client):
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
    ) as mock_post:
        response = client.post(
            "/ask",
            json={"question": "anything", "limit": 5},
        )

    assert response.status_code == 200
    mock_post.assert_not_called()


# ---------------------------------------------------------------------------
# 8. Source identifiers correspond to the retrieved chunks
# ---------------------------------------------------------------------------

def test_ask_sources_match_retrieved_chunks(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Chunk zero content.", _unit(0)),
        (1, "Chunk one content.", _unit(1)),
        (2, "Chunk two content.", _unit(2)),
    ])

    # Model output mentions a fabricated source id — the response must
    # still use the real retrieval ids, not the invented one.
    fake_content = "Answer citing [document_id=999, chunk_index=99]."
    mock_post = MagicMock(
        status_code=200,
        json=MagicMock(return_value={
            "message": {"role": "assistant", "content": fake_content}
        }),
        raise_for_status=MagicMock(return_value=None),
    )

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.services.generation.httpx.post",
        return_value=mock_post,
    ):
        response = client.post(
            "/ask",
            json={"question": "q", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()

    real_chunk_ids = {c.id for c in chunks}
    returned_chunk_ids = {s["chunk_id"] for s in body["sources"]}
    assert returned_chunk_ids == real_chunk_ids

    # The model's fabricated source must not appear in sources.
    for s in body["sources"]:
        assert s["chunk_id"] in real_chunk_ids
        assert s["document_id"] == doc.id