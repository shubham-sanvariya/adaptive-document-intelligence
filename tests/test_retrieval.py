from unittest.mock import patch

import pytest

from app.models import Document, DocumentChunk
from app.services.retrieval import search_similar_chunks
from app.core.config import settings


DIM = 768


def _unit(index: int) -> list[float]:
    v = [0.0] * DIM
    v[index] = 1.0
    return v


def _make_document(db_session, title: str = "Doc") -> Document:
    doc = Document(title=title, content="placeholder")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


def _make_chunk(db_session, document, index, content, embedding):
    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=index,
        content=content,
        embedding=embedding,
    )
    db_session.add(chunk)
    db_session.commit()
    db_session.refresh(chunk)
    return chunk


def test_relevant_chunks_are_returned(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc, 0, "relevant content", _unit(0))

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "query")

    assert len(results) == 1
    returned_chunk, distance = results[0]
    assert returned_chunk.id == chunk.id
    assert returned_chunk.content == "relevant content"
    assert distance == pytest.approx(0.0, abs=1e-6)


def test_results_are_ordered_by_cosine_distance(db_session):
    doc = _make_document(db_session)

    identical = _make_chunk(db_session, doc, 0, "identical", _unit(0))

    mixed_vec = [0.0] * DIM
    mixed_vec[0] = 1.0
    mixed_vec[1] = 1.0
    middle = _make_chunk(db_session, doc, 1, "diagonal", mixed_vec)

    orthogonal = _make_chunk(db_session, doc, 2, "orthogonal", _unit(1))

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "query", limit=10)

    ordered_ids = [c.id for c, _ in results]
    assert ordered_ids == [identical.id, middle.id, orthogonal.id]

    distances = [d for _, d in results]
    assert distances[0] < distances[1] < distances[2]
    assert distances[0] == pytest.approx(0.0, abs=1e-6)
    assert distances[2] == pytest.approx(1.0, abs=1e-6)


def test_results_respect_limit(db_session):
    doc = _make_document(db_session)
    for i in range(10):
        _make_chunk(db_session, doc, i, f"chunk {i}", _unit(i))

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "query", limit=3)

    assert len(results) == 3


def test_chunks_without_embeddings_are_excluded(db_session):
    doc = _make_document(db_session)
    with_emb = _make_chunk(db_session, doc, 0, "has embedding", _unit(0))

    without_emb = DocumentChunk(
        document_id=doc.id,
        chunk_index=1,
        content="no embedding",
        embedding=None,
    )
    db_session.add(without_emb)
    db_session.commit()

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "query", limit=10)

    result_ids = {c.id for c, _ in results}
    assert with_emb.id in result_ids
    assert without_emb.id not in result_ids


def test_empty_database_returns_empty_list(db_session):
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "query")

    assert results == []


def test_query_text_is_passed_to_generate_embedding(db_session):
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ) as mock_embed:
        search_similar_chunks(db_session, "how much vacation can I take?")

    mock_embed.assert_called_once_with(
        "how much vacation can I take?",
        model=settings.EMBEDDING_MODEL,
    )

def test_search_returns_chunks_from_multiple_documents(db_session):
    # Two separate documents, each with one relevant chunk.
    doc_a = _make_document(db_session, title="Doc A")
    doc_b = _make_document(db_session, title="Doc B")

    chunk_a = _make_chunk(db_session, doc_a, 0, "chunk in A", _unit(0))
    chunk_b = _make_chunk(db_session, doc_b, 0, "chunk in B", _unit(1))

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "query", limit=5)

    assert len(results) == 2
    returned_chunks = [c for c, _ in results]
    returned_doc_ids = {c.document_id for c in returned_chunks}

    assert returned_doc_ids == {doc_a.id, doc_b.id}
    assert {c.id for c in returned_chunks} == {chunk_a.id, chunk_b.id}

def test_equal_distances_are_ordered_by_chunk_id(db_session):
    # Single document. Two chunks with the SAME embedding → identical distance.
    doc = _make_document(db_session)

    chunk_first = _make_chunk(db_session, doc, 0, "first chunk", _unit(0))
    chunk_second = _make_chunk(db_session, doc, 1, "second chunk", _unit(0))

    # Confirm the setup: both chunks have identical embeddings.
    assert chunk_first.embedding == chunk_second.embedding

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "query", limit=10)

    assert len(results) == 2
    assert results[0][1] == pytest.approx(results[1][1])  # distances equal

    # Tiebreaker: lower chunk id first.
    returned_ids = [c.id for c, _ in results]
    assert returned_ids == [chunk_first.id, chunk_second.id]