import httpx
import pytest
from sqlalchemy import select

from app.models import Document, DocumentChunk
from app.services.chunking import chunk_text
from app.services.document_ingestion import ingest_document_chunks


def _make_document(db_session, content: str, title: str = "Doc") -> Document:
    doc = Document(title=title, content=content)
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


# ---------------------------------------------------------------------------
# Existing: happy paths
# ---------------------------------------------------------------------------

def test_short_document_produces_one_chunk(db_session, mock_embedding):
    doc = _make_document(db_session, "Short content.")
    chunks = ingest_document_chunks(db_session, doc)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].document_id == doc.id
    assert chunks[0].id is not None


def test_long_document_produces_multiple_chunks(db_session, mock_embedding):
    doc = _make_document(db_session, "A" * 5000)
    chunks = ingest_document_chunks(db_session, doc)

    assert len(chunks) > 1
    assert all(c.document_id == doc.id for c in chunks)


def test_chunk_indices_are_sequential_from_zero(db_session, mock_embedding):
    doc = _make_document(db_session, "B" * 3500)
    chunks = ingest_document_chunks(db_session, doc)

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_every_chunk_references_the_parent_document(db_session, mock_embedding):
    doc = _make_document(db_session, "C" * 3000)
    chunks = ingest_document_chunks(db_session, doc)

    for chunk in chunks:
        assert chunk.document_id == doc.id


def test_chunk_content_matches_chunk_text_output(db_session, mock_embedding):
    content = "D" * 2500
    doc = _make_document(db_session, content)

    chunks = ingest_document_chunks(db_session, doc, chunk_size=1000, overlap=150)
    expected = chunk_text(content, chunk_size=1000, overlap=150)

    assert [c.content for c in chunks] == expected


# ---------------------------------------------------------------------------
# NEW: embeddings are attached to chunks
# ---------------------------------------------------------------------------

def test_every_chunk_receives_an_embedding(db_session, mock_embedding):
    doc = _make_document(db_session, "E" * 3000)
    chunks = ingest_document_chunks(db_session, doc)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.embedding is not None
        assert len(chunk.embedding) == 768


def test_embedding_called_with_each_chunk_content(db_session, mock_embedding):
    content = "The quick brown fox jumps over the lazy dog. " * 100  # > 1 chunk
    doc = _make_document(db_session, content)

    chunks = ingest_document_chunks(db_session, doc, chunk_size=500, overlap=50)

    # Each call should receive one of the chunk contents — not the whole doc.
    called_with = [call.args[0] for call in mock_embedding.call_args_list]
    expected_chunk_contents = [c.content for c in chunks]
    assert called_with == expected_chunk_contents

    # And the whole document must never be passed as a single input.
    assert content not in called_with


def test_embedding_call_count_matches_chunk_count(db_session, mock_embedding):
    doc = _make_document(db_session, "F" * 4000)

    chunks = ingest_document_chunks(db_session, doc, chunk_size=1000, overlap=100)

    assert mock_embedding.call_count == len(chunks)
    assert mock_embedding.call_count > 1


# ---------------------------------------------------------------------------
# NEW: failure handling — caller owns the transaction
# ---------------------------------------------------------------------------

def test_embedding_failure_does_not_commit_partial_work(db_session, monkeypatch):
    # First call succeeds, second raises — simulating a mid-ingestion failure.
    calls = {"n": 0}
    fake_embedding = [0.1] * 768

    def flaky_embedding(text: str) -> list[float]:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise httpx.ConnectError("ollama went away")
        return fake_embedding

    monkeypatch.setattr(
        "app.services.document_ingestion.generate_embedding",
        flaky_embedding,
    )

    doc = _make_document(db_session, "G" * 3000)  # definitely > 1 chunk

    with pytest.raises(httpx.ConnectError):
        ingest_document_chunks(db_session, doc)

    # The service did not commit. Because the outer transaction is still
    # open (and will be rolled back at teardown by the fixture), a fresh
    # query in the SAME session sees no chunks for this document yet.
    remaining = db_session.execute(
        select(DocumentChunk).where(DocumentChunk.document_id == doc.id)
    ).scalars().all()
    assert remaining == []


# ---------------------------------------------------------------------------
# Existing: service does not commit independently
# ---------------------------------------------------------------------------

def test_service_does_not_commit_independently(db_session, mock_embedding):
    doc = _make_document(db_session, "H" * 3000)
    ingest_document_chunks(db_session, doc)

    db_session.rollback()

    assert db_session.execute(select(DocumentChunk)).scalars().all() == []