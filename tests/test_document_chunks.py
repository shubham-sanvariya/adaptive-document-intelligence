import pytest
from sqlalchemy.exc import IntegrityError

from app.models import Document, DocumentChunk


# ---------------------------------------------------------------------------
# 1. A chunk can be inserted for an existing document
# ---------------------------------------------------------------------------

def test_chunk_can_be_inserted_for_existing_document(db_session):
    doc = Document(title="Parent", content="Body")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        content="First chunk",
    )
    db_session.add(chunk)
    db_session.commit()
    db_session.refresh(chunk)

    assert chunk.id is not None
    assert chunk.document_id == doc.id
    assert chunk.chunk_index == 0
    assert chunk.content == "First chunk"
    assert chunk.created_at is not None


# ---------------------------------------------------------------------------
# 2. A chunk can reference a valid parent document
# ---------------------------------------------------------------------------

def test_chunk_references_existing_document(db_session):
    doc = Document(title="Parent", content="Body")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        content="Chunk text",
    )
    db_session.add(chunk)
    db_session.commit()

    stored = db_session.get(DocumentChunk, chunk.id)
    assert stored is not None
    assert stored.document_id == doc.id

    # Parent still exists
    parent = db_session.get(Document, doc.id)
    assert parent is not None
    assert parent.id == stored.document_id


# ---------------------------------------------------------------------------
# 3. Two chunks can share a document but have different indices
# ---------------------------------------------------------------------------

def test_multiple_chunks_same_document_different_indices(db_session):
    doc = Document(title="Parent", content="Body")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    db_session.add_all([
        DocumentChunk(document_id=doc.id, chunk_index=0, content="first"),
        DocumentChunk(document_id=doc.id, chunk_index=1, content="second"),
        DocumentChunk(document_id=doc.id, chunk_index=2, content="third"),
    ])
    db_session.commit()

    chunks = (
        db_session.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )

    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert [c.content for c in chunks] == ["first", "second", "third"]


# ---------------------------------------------------------------------------
# 4. Duplicate indices within one document are rejected
# ---------------------------------------------------------------------------

def test_duplicate_chunk_index_for_same_document_rejected(db_session):
    doc = Document(title="Parent", content="Body")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    db_session.add(DocumentChunk(document_id=doc.id, chunk_index=0, content="first"))
    db_session.commit()

    db_session.add(DocumentChunk(document_id=doc.id, chunk_index=0, content="dup"))

    with pytest.raises(IntegrityError):
        db_session.commit()


# ---------------------------------------------------------------------------
# 5. A chunk cannot reference a nonexistent document
# ---------------------------------------------------------------------------

def test_chunk_with_nonexistent_document_rejected(db_session):
    chunk = DocumentChunk(
        document_id=999_999,
        chunk_index=0,
        content="orphan",
    )
    db_session.add(chunk)

    with pytest.raises(IntegrityError):
        db_session.commit()