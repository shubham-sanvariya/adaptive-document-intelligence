from unittest.mock import patch

from app.models import Document, DocumentChunk
from app.services.retrieval import search_similar_chunks


DIM = 768


def _unit(index: int) -> list[float]:
    """A unit vector with 1.0 at position `index` and 0.0 elsewhere."""
    v = [0.0] * DIM
    v[index] = 1.0
    return v


def _make_document(db_session, title: str = "Doc") -> Document:
    doc = Document(title=title, content="placeholder content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


def _make_chunk(db_session, document: Document, index: int, content: str, embedding) -> DocumentChunk:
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


# ---------------------------------------------------------------------------
# 1. Relevant chunks are returned
# ---------------------------------------------------------------------------

def test_relevant_chunks_are_returned(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc, 0, "relevant content", _unit(0))

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "irrelevant query text")

    assert len(results) == 1
    assert results[0].id == chunk.id
    assert results[0].content == "relevant content"


# ---------------------------------------------------------------------------
# 2. Ordering by cosine distance
# ---------------------------------------------------------------------------

def test_results_are_ordered_by_cosine_distance(db_session):
    doc = _make_document(db_session)

    # Query vector will be _unit(0).
    # - closest: unit(0)          → distance 0
    # - middle:  unit(0) + unit(1) → cosine distance ≈ 0.293
    # - farthest: unit(1)         → distance 1.0 (orthogonal)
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
        results = search_similar_chunks(db_session, "anything", limit=10)

    assert [r.id for r in results] == [identical.id, middle.id, orthogonal.id]


# ---------------------------------------------------------------------------
# 3. Result count respects limit
# ---------------------------------------------------------------------------

def test_results_respect_limit(db_session):
    doc = _make_document(db_session)
    for i in range(10):
        _make_chunk(db_session, doc, i, f"chunk {i}", _unit(i))

    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "anything", limit=3)

    assert len(results) == 3


# ---------------------------------------------------------------------------
# 4. Chunks without embeddings aren't returned
# ---------------------------------------------------------------------------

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
        results = search_similar_chunks(db_session, "anything", limit=10)

    result_ids = {r.id for r in results}
    assert with_emb.id in result_ids
    assert without_emb.id not in result_ids


# ---------------------------------------------------------------------------
# 5. Empty database returns an empty list
# ---------------------------------------------------------------------------

def test_empty_database_returns_empty_list(db_session):
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ):
        results = search_similar_chunks(db_session, "anything")

    assert results == []


# ---------------------------------------------------------------------------
# 6. Query text is passed to the embedding function
# ---------------------------------------------------------------------------

def test_query_text_is_passed_to_generate_embedding(db_session):
    with patch(
        "app.services.retrieval.generate_embedding",
        return_value=_unit(0),
    ) as mock_embed:
        search_similar_chunks(db_session, "how much vacation can I take?")

    mock_embed.assert_called_once_with("how much vacation can I take?")