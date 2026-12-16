"""
Endpoint tests for POST /ask.

Covers the full dual-source pipeline:
  - Single embedding generation (one call, reused for both retrievals).
  - Dual retrieval (chunks + memories).
  - Unified context construction.
  - Generation.
  - Dual citation validation.
  - Response with all six fields.
"""

from unittest.mock import patch

import pytest

from app.core.config import settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.memory import Memory, MemoryType
from app.services.memory_persistence import create_memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIM = 768


def _unit(index: int = 0) -> list[float]:
    v = [0.0] * DIM
    v[index] = 1.0
    return v


def _make_document_with_chunks(db_session, chunks_spec):
    """chunks_spec: list of (chunk_index, content, embedding)."""
    doc = Document(title="Doc", content="x")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunks = []
    for chunk_index, content, embedding in chunks_spec:
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=chunk_index,
            content=content,
            embedding=embedding,
        )
        db_session.add(chunk)
        chunks.append(chunk)
    db_session.commit()
    for c in chunks:
        db_session.refresh(c)
    return doc, chunks


def _make_embedded_memory(db_session, *, content: str = "A memory.") -> Memory:
    m = create_memory(
        db_session,
        content=content,
        memory_type=MemoryType.FACT,
        confidence=0.9,
    )
    m.embedding = _unit()
    m.embedding_model = settings.EMBEDDING_MODEL
    db_session.commit()
    db_session.refresh(m)
    return m


# ===========================================================================
# Single embedding — the refactor's contract
# ===========================================================================

def test_ask_calls_generate_embedding_once(client, db_session):
    """The endpoint must generate the question embedding exactly once."""
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Some content.", _unit(0)),
    ])

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ) as mock_embed, patch(
        "app.main.generate_answer",
        return_value="An answer.",
    ):
        response = client.post(
            "/ask",
            json={"question": "What is the content?", "limit": 5},
        )

    assert response.status_code == 200
    mock_embed.assert_called_once_with(
        "What is the content?", model=settings.EMBEDDING_MODEL
    )


# ===========================================================================
# Happy path — documents and memories
# ===========================================================================

def test_ask_returns_answer_with_documents_and_memories(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Employees get 20 days of leave.", _unit(0)),
    ])
    memory = _make_embedded_memory(db_session, content="User prefers metric units.")

    answer = (
        f"Employees get 20 days [document_id={doc.id}, chunk_index=0]. "
        f"User prefers metric units [memory_id={memory.id}]."
    )

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        return_value=answer,
    ):
        response = client.post(
            "/ask",
            json={"question": "Leave policy?", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "Leave policy?"
    assert body["answer"] == answer
    assert len(body["sources"]) == 1
    assert len(body["memories"]) == 1
    assert body["citation_validation"]["all_valid"] is True
    assert body["memory_citation_validation"]["all_valid"] is True


# ===========================================================================
# Documents-only
# ===========================================================================

def test_ask_documents_only(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Employees get 20 days.", _unit(0)),
    ])

    answer = f"Employees get 20 days [document_id={doc.id}, chunk_index=0]."

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        return_value=answer,
    ):
        response = client.post("/ask", json={"question": "Leave?", "limit": 5})

    body = response.json()
    assert len(body["sources"]) == 1
    assert body["memories"] == []
    assert body["citation_validation"]["all_valid"] is True
    assert body["memory_citation_validation"]["has_citations"] is False


# ===========================================================================
# Memories-only — the new case that the old endpoint would have skipped
# ===========================================================================

def test_ask_memories_only_proceeds_to_generation(client, db_session):
    """Chunks empty, memories present — LLM is still called."""
    memory = _make_embedded_memory(db_session, content="The app uses PostgreSQL.")

    answer = f"The app uses PostgreSQL [memory_id={memory.id}]."

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        return_value=answer,
    ) as mock_generate:
        response = client.post("/ask", json={"question": "DB?", "limit": 5})

    assert response.status_code == 200
    mock_generate.assert_called_once()

    body = response.json()
    assert body["sources"] == []
    assert len(body["memories"]) == 1
    assert body["memories"][0]["memory_id"] == memory.id
    assert body["memory_citation_validation"]["all_valid"] is True


# ===========================================================================
# Empty retrieval — early return, no LLM call
# ===========================================================================

def test_ask_empty_retrieval_returns_insufficient_info(client):
    """Both chunks and memories empty → early return without LLM."""
    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
    ) as mock_generate:
        response = client.post("/ask", json={"question": "anything", "limit": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == []
    assert body["memories"] == []
    assert body["citation_validation"]["has_citations"] is False
    assert body["memory_citation_validation"]["has_citations"] is False
    mock_generate.assert_not_called()


# ===========================================================================
# Citation validation — documents
# ===========================================================================

def test_ask_invalid_document_citation(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Content.", _unit(0)),
    ])

    answer = "Fact [document_id=999, chunk_index=99]."   # invalid IDs

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        return_value=answer,
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    body = response.json()
    assert body["citation_validation"]["has_citations"] is True
    assert body["citation_validation"]["all_valid"] is False
    assert body["citation_validation"]["invalid_citations"] == [
        {"document_id": 999, "chunk_index": 99}
    ]


def test_ask_no_citations(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Content.", _unit(0)),
    ])

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        return_value="An answer with no citations.",
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    body = response.json()
    assert body["citation_validation"]["has_citations"] is False
    assert body["citation_validation"]["all_valid"] is True
    assert body["memory_citation_validation"]["has_citations"] is False


# ===========================================================================
# Citation validation — memories
# ===========================================================================

def test_ask_invalid_memory_citation(client, db_session):
    memory = _make_embedded_memory(db_session, content="A memory.")

    answer = "Fact [memory_id=999999]."   # invalid

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        return_value=answer,
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    body = response.json()
    assert body["memory_citation_validation"]["has_citations"] is True
    assert body["memory_citation_validation"]["all_valid"] is False
    assert body["memory_citation_validation"]["invalid_citations"] == [
        {"memory_id": 999999}
    ]


# ===========================================================================
# Memory sources populated from retrieved (not LLM)
# ===========================================================================

def test_memory_sources_from_retrieved_not_llm_output(client, db_session):
    """The memories list contains retrieved memories, not whatever the
    LLM cites."""
    memory = _make_embedded_memory(db_session, content="The real memory.")

    # LLM cites a fake ID.
    answer = "Answer [memory_id=999999]."

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        return_value=answer,
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    body = response.json()
    # Retrieved memory is in sources, not the LLM's fake ID.
    assert len(body["memories"]) == 1
    assert body["memories"][0]["memory_id"] == memory.id

    # The fake citation is flagged as invalid.
    assert body["memory_citation_validation"]["all_valid"] is False
    assert {"memory_id": 999999} in body["memory_citation_validation"]["invalid_citations"]


# ===========================================================================
# Context passed to generation includes both formats
# ===========================================================================

def test_ask_context_includes_both_source_formats(client, db_session):
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Doc content.", _unit(0)),
    ])
    memory = _make_embedded_memory(db_session, content="Memory content.")

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        return_value="An answer.",
    ) as mock_generate:
        client.post("/ask", json={"question": "What?", "limit": 5})

    # Inspect the context arg (second positional arg to generate_answer).
    assert mock_generate.called
    call_args = mock_generate.call_args
    context = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("context")

    assert context is not None

    assert "DOCUMENT SOURCES" in context
    assert "MEMORY SOURCES" in context
    assert f"[document_id={doc.id}, chunk_index=0]" in context
    assert f"[memory_id={memory.id}]" in context


# ===========================================================================
# Error handling
# ===========================================================================

def test_ask_returns_503_when_embedding_service_unavailable(client, db_session):
    from app.services.errors import OllamaUnavailableError

    with patch(
        "app.main.generate_embedding",
        side_effect=OllamaUnavailableError("down"),
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    assert response.status_code == 503


def test_ask_returns_503_when_generation_service_unavailable(client, db_session):
    from app.services.errors import OllamaUnavailableError

    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Content.", _unit(0)),
    ])

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        side_effect=OllamaUnavailableError("down"),
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    assert response.status_code == 503


def test_ask_returns_502_when_generation_returns_bad_response(client, db_session):
    from app.services.errors import OllamaBadResponseError

    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Content.", _unit(0)),
    ])

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ), patch(
        "app.main.generate_answer",
        side_effect=OllamaBadResponseError("garbage"),
    ):
        response = client.post("/ask", json={"question": "q", "limit": 5})

    assert response.status_code == 502


# ===========================================================================
# Input validation — whitespace stripping
# ===========================================================================

def test_ask_whitespace_only_question_returns_422(client):
    """A whitespace-only question is rejected by the schema."""
    response = client.post("/ask", json={"question": "   \n\t ", "limit": 5})
    assert response.status_code == 422


def test_ask_strips_surrounding_whitespace(client, db_session):
    """Surrounding whitespace is stripped before processing."""
    doc, chunks = _make_document_with_chunks(db_session, [
        (0, "Content.", _unit(0)),
    ])

    with patch(
        "app.main.generate_embedding",
        return_value=_unit(0),
    ) as mock_embed, patch(
        "app.main.generate_answer",
        return_value="Answer.",
    ):
        response = client.post(
            "/ask",
            json={"question": "  What?  ", "limit": 5},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "What?"

    # The stripped question reaches generate_embedding.
    mock_embed.assert_called_once()
    args, _ = mock_embed.call_args
    assert args[0] == "What?"