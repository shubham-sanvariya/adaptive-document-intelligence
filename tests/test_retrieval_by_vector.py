from unittest.mock import patch

import pytest

from app.core.config import settings

from app.models import DocumentChunk, Document
from app.models.memory import Memory, MemoryType
from app.services.retrieval import (
    search_chunks_by_vector,
    search_similar_chunks,
)
from app.services.memory_retrieval import (
    search_memories_by_vector,
    search_memories,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unit_vector(dim: int = 768, index: int = 0) -> list[float]:
    v = [0.0] * dim
    v[index] = 1.0
    return v


def _make_document_with_chunk(
    db_session,
    *,
    content: str = "chunk content",
    chunk_index: int = 0,
    embedding: list[float] | None = None,
) -> DocumentChunk:
    doc = Document(title="Doc", content="doc content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=chunk_index,
        content=content,
        embedding=embedding if embedding is not None else _unit_vector(index=chunk_index),
    )
    db_session.add(chunk)
    db_session.commit()
    db_session.refresh(chunk)
    return chunk


def _make_memory(
    db_session,
    *,
    content: str = "A memory.",
    memory_type: MemoryType = MemoryType.FACT,
    user_id: int | None = None,
    embedding: list[float] | None = None,
    embedding_model: str | None = None,
) -> Memory:
    from app.services.memory_persistence import create_memory
    m = create_memory(
        db_session,
        content=content,
        memory_type=memory_type,
        confidence=0.9,
        user_id=user_id,
    )
    if embedding is not None:
        m.embedding = embedding
        m.embedding_model = embedding_model or settings.EMBEDDING_MODEL
        db_session.flush()
    return m


# ===========================================================================
# search_chunks_by_vector
# ===========================================================================

def test_search_chunks_by_vector_returns_matching_chunks(db_session):
    chunk = _make_document_with_chunk(
        db_session, chunk_index=0, embedding=_unit_vector(index=0)
    )

    results = search_chunks_by_vector(db_session, _unit_vector(index=0))

    assert len(results) == 1
    assert results[0][0].id == chunk.id
    assert results[0][1] == pytest.approx(0.0, abs=1e-6)


def test_search_chunks_by_vector_respects_limit(db_session):
    for i in range(5):
        _make_document_with_chunk(db_session, chunk_index=i, embedding=_unit_vector(index=i))

    results = search_chunks_by_vector(db_session, _unit_vector(index=0), limit=3)

    assert len(results) == 3


def test_search_chunks_by_vector_orders_by_distance(db_session):
    close = _make_document_with_chunk(db_session, chunk_index=0, embedding=_unit_vector(index=0))
    far = _make_document_with_chunk(db_session, chunk_index=1, embedding=_unit_vector(index=1))

    results = search_chunks_by_vector(db_session, _unit_vector(index=0))

    assert results[0][0].id == close.id
    assert results[1][0].id == far.id


def test_search_chunks_by_vector_invalid_limit_rejected(db_session):
    for bad in [0, -1, True, 1.5, "5"]:
        with pytest.raises(ValueError, match="limit"):
            search_chunks_by_vector(db_session, _unit_vector(), limit=bad)


def test_search_chunks_by_vector_wrong_dimension_rejected(db_session):
    with pytest.raises(ValueError, match="dimensions"):
        search_chunks_by_vector(db_session, [0.1] * 512)


def test_search_chunks_by_vector_non_numeric_vec_rejected(db_session):
    with pytest.raises(ValueError, match="numeric"):
        search_chunks_by_vector(db_session, ["a"] * 768)  # type: ignore[arg-type]


def test_search_chunks_by_vector_does_not_call_generate_embedding(db_session):
    """The vector-based function must not generate its own embedding."""
    with patch(
        "app.services.retrieval.generate_embedding",
    ) as mock_embed:
        search_chunks_by_vector(db_session, _unit_vector())

    mock_embed.assert_not_called()


# ===========================================================================
# search_similar_chunks (wrapper) — backward compatibility
# ===========================================================================

def test_search_similar_chunks_wrapper_unchanged(db_session):
    """The text-based wrapper still works — generates an embedding and
    delegates to search_chunks_by_vector."""
    chunk = _make_document_with_chunk(db_session, chunk_index=0, embedding=_unit_vector(index=0))

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ) as mock_embed:
        results = search_similar_chunks(db_session, "test query")

    mock_embed.assert_called_once()
    assert len(results) == 1
    assert results[0][0].id == chunk.id


def test_search_similar_chunks_wrapper_rejects_empty_query(db_session):
    with pytest.raises(ValueError, match="query"):
        search_similar_chunks(db_session, "")


# ===========================================================================
# search_memories_by_vector
# ===========================================================================

def test_search_memories_by_vector_returns_matching_memories(db_session):
    memory = _make_memory(
        db_session,
        content="Matching.",
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )

    results = search_memories_by_vector(db_session, _unit_vector(index=0))

    assert len(results) == 1
    assert results[0][0].id == memory.id
    assert results[0][1] == pytest.approx(0.0, abs=1e-6)


def test_search_memories_by_vector_filters_active(db_session):
    active = _make_memory(
        db_session, content="Active.",
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )
    inactive = _make_memory(
        db_session, content="Inactive.",
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )
    inactive.active = False
    db_session.flush()

    results = search_memories_by_vector(db_session, _unit_vector(index=0))

    ids = {m.id for m, _ in results}
    assert active.id in ids
    assert inactive.id not in ids


def test_search_memories_by_vector_filters_user_scope(db_session):
    null_user = _make_memory(
        db_session, content="Null.", user_id=None,
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )
    user5 = _make_memory(
        db_session, content="User 5.", user_id=5,
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )

    # Default: NULL scope.
    null_results = search_memories_by_vector(db_session, _unit_vector(index=0))
    null_ids = {m.id for m, _ in null_results}
    assert null_user.id in null_ids
    assert user5.id not in null_ids

    # Explicit user_id=5.
    user_results = search_memories_by_vector(db_session, _unit_vector(index=0), user_id=5)
    user_ids = {m.id for m, _ in user_results}
    assert user5.id in user_ids
    assert null_user.id not in user_ids


def test_search_memories_by_vector_filters_embedding_model(db_session):
    current = _make_memory(
        db_session, content="Current model.",
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )
    old = _make_memory(
        db_session, content="Old model.",
        embedding=_unit_vector(index=0),
        embedding_model="old-model:v1",
    )

    results = search_memories_by_vector(db_session, _unit_vector(index=0))
    ids = {m.id for m, _ in results}
    assert current.id in ids
    assert old.id not in ids


def test_search_memories_by_vector_respects_max_distance(db_session):
    close = _make_memory(
        db_session, content="Close.",
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )
    far = _make_memory(
        db_session, content="Far.",
        embedding=_unit_vector(index=1),
        embedding_model=settings.EMBEDDING_MODEL,
    )

    results = search_memories_by_vector(
        db_session, _unit_vector(index=0), max_distance=0.5
    )

    ids = {m.id for m, _ in results}
    assert close.id in ids
    assert far.id not in ids


def test_search_memories_by_vector_invalid_limit_rejected(db_session):
    for bad in [0, -1, True, 1.5, "5"]:
        with pytest.raises(ValueError, match="limit"):
            search_memories_by_vector(db_session, _unit_vector(), limit=bad)


def test_search_memories_by_vector_wrong_dimension_rejected(db_session):
    with pytest.raises(ValueError, match="dimensions"):
        search_memories_by_vector(db_session, [0.1] * 512)


def test_search_memories_by_vector_does_not_call_generate_embedding(db_session):
    """The vector-based function must not generate its own embedding."""
    with patch(
        "app.services.memory_retrieval.generate_embedding",
    ) as mock_embed:
        search_memories_by_vector(db_session, _unit_vector())

    mock_embed.assert_not_called()


# ===========================================================================
# search_memories (wrapper) — backward compatibility
# ===========================================================================

def test_search_memories_wrapper_unchanged(db_session):
    memory = _make_memory(
        db_session,
        content="Wrapper test.",
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ) as mock_embed:
        results = search_memories(db_session, "test query")

    mock_embed.assert_called_once()
    assert len(results) == 1
    assert results[0][0].id == memory.id


def test_search_memories_wrapper_rejects_empty_query(db_session):
    with pytest.raises(ValueError, match="query"):
        search_memories(db_session, "")


# ===========================================================================
# Shared vector — one embedding, two retrievals
# ===========================================================================

def test_single_embedding_used_by_both_retrievers(db_session):
    """Simulate the /ask flow: generate one embedding, pass it to both
    retrievers, verify both return results — no second embedding call."""
    chunk = _make_document_with_chunk(db_session, chunk_index=0, embedding=_unit_vector(index=0))
    memory = _make_memory(
        db_session,
        content="Shared vector test.",
        embedding=_unit_vector(index=0),
        embedding_model=settings.EMBEDDING_MODEL,
    )

    query_vec = _unit_vector(index=0)

    # Both retrievers use the SAME query_vec — no generate_embedding calls.
    with patch(
        "app.services.retrieval.generate_embedding",
    ) as mock_chunks_embed, patch(
        "app.services.memory_retrieval.generate_embedding",
    ) as mock_memories_embed:
        chunk_results = search_chunks_by_vector(db_session, query_vec, limit=5)
        memory_results = search_memories_by_vector(db_session, query_vec, limit=5)

    # Neither retriever generated its own embedding.
    mock_chunks_embed.assert_not_called()
    mock_memories_embed.assert_not_called()

    # Both produced results.
    assert len(chunk_results) == 1
    assert chunk_results[0][0].id == chunk.id
    assert len(memory_results) == 1
    assert memory_results[0][0].id == memory.id