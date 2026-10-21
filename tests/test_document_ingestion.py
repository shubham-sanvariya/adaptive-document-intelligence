import pytest
from sqlalchemy import select

from app.models import Document, DocumentChunk
from app.services.chunking import chunk_text
from app.services.document_ingestion import ingest_document_chunks


def _make_document(db_session, content: str) -> Document:
    """Helper: insert a Document and return it (id is set)."""
    doc = Document(title="Doc", content=content)
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


# ---------------------------------------------------------------------------
# Short document → one chunk
# ---------------------------------------------------------------------------

def test_short_document_produces_one_chunk(db_session):
    doc = _make_document(db_session, "Short content that fits easily.")

    chunks = ingest_document_chunks(db_session, doc)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].document_id == doc.id
    assert chunks[0].id is not None  # flush populated the id


# ---------------------------------------------------------------------------
# Long document → multiple chunks
# ---------------------------------------------------------------------------

def test_long_document_produces_multiple_chunks(db_session):
    long_content = "A" * 5000  # definitely more than one 1000-char chunk
    doc = _make_document(db_session, long_content)

    chunks = ingest_document_chunks(db_session, doc)

    assert len(chunks) > 1
    assert all(c.document_id == doc.id for c in chunks)


# ---------------------------------------------------------------------------
# Chunk indices start at 0 and increase sequentially
# ---------------------------------------------------------------------------

def test_chunk_indices_are_sequential_from_zero(db_session):
    doc = _make_document(db_session, "B" * 3500)

    chunks = ingest_document_chunks(db_session, doc)

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


# ---------------------------------------------------------------------------
# Chunk ownership
# ---------------------------------------------------------------------------

def test_every_chunk_references_the_parent_document(db_session):
    doc = _make_document(db_session, "C" * 3000)

    chunks = ingest_document_chunks(db_session, doc)

    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.document_id == doc.id


# ---------------------------------------------------------------------------
# Chunk content matches chunk_text() output
# ---------------------------------------------------------------------------

def test_chunk_content_matches_chunk_text_output(db_session):
    content = "D" * 2500
    doc = _make_document(db_session, content)

    chunks = ingest_document_chunks(db_session, doc, chunk_size=1000, overlap=150)
    expected = chunk_text(content, chunk_size=1000, overlap=150)

    assert [c.content for c in chunks] == expected


# ---------------------------------------------------------------------------
# Service does not commit — caller controls the transaction
# ---------------------------------------------------------------------------

def test_service_does_not_commit_independently(db_session):
    doc = _make_document(db_session, "E" * 3000)

    ingest_document_chunks(db_session, doc)

    # Everything is only staged in the current transaction. Roll it back.
    db_session.rollback()

    # Using the SAME session is unreliable (identity map caches objects).
    # Verify via a fresh query — no rows should remain after rollback.
    assert db_session.execute(select(DocumentChunk)).scalars().all() == []
    # The document itself was committed earlier in _make_document, so it
    # still exists; the point is the chunks went away.
    assert db_session.execute(select(Document)).scalars().all() != []

FAKE_EMBEDDING = [0.1] * 768

@pytest.fixture(autouse=True)
def mock_generate_embedding(monkeypatch):
    """Every test in this module gets a fake embedding."""
    def fake_embedding(_text: str) -> list[float]:
        return FAKE_EMBEDDING

    monkeypatch.setattr(
        "app.services.document_ingestion.generate_embedding",
        fake_embedding,
    )

def test_chunks_get_embeddings(db_session):
    doc = Document(title="Doc", content="A" * 3000)
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunks = ingest_document_chunks(db_session, doc)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.embedding is not None
        assert len(chunk.embedding) == 768
        assert chunk.embedding == FAKE_EMBEDDING