from datetime import datetime

import pytest
from sqlalchemy.exc import IntegrityError

from app.models import Document
from app.models.memory import Memory, MemoryType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_document(db_session, title: str = "Doc") -> Document:
    doc = Document(title=title, content="content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


def _make_memory(
    db_session,
    *,
    content: str = "A memory.",
    memory_type: MemoryType = MemoryType.FACT,
    document_id: int | None = None,
    chunk_index: int | None = None,
    confidence: float | None = 0.9,
    user_id: int | None = None,
) -> Memory:
    m = Memory(
        user_id=user_id,
        memory_type=memory_type,
        content=content,
        source_document_id=document_id,
        source_chunk_index=chunk_index,
        confidence=confidence,
    )
    db_session.add(m)
    db_session.commit()
    db_session.refresh(m)
    return m


# ---------------------------------------------------------------------------
# Creation — one test per memory type
# ---------------------------------------------------------------------------

def test_create_fact_memory(db_session):
    doc = _make_document(db_session)

    m = _make_memory(
        db_session,
        content="The project uses PostgreSQL.",
        memory_type=MemoryType.FACT,
        document_id=doc.id,
        chunk_index=0,
        confidence=0.95,
    )

    assert m.id is not None
    assert m.memory_type == MemoryType.FACT
    assert m.content == "The project uses PostgreSQL."
    assert m.source_document_id == doc.id
    assert m.source_chunk_index == 0
    assert m.confidence == 0.95
    assert m.active is True
    assert m.superseded_by is None
    assert m.created_at is not None
    assert m.updated_at is not None


def test_create_preference_memory_without_source(db_session):
    """PREFERENCE memories may have no source document."""
    m = _make_memory(
        db_session,
        content="Prefer concise technical explanations.",
        memory_type=MemoryType.PREFERENCE,
        document_id=None,
        chunk_index=None,
        confidence=None,
    )

    assert m.id is not None
    assert m.memory_type == MemoryType.PREFERENCE
    assert m.source_document_id is None
    assert m.source_chunk_index is None
    assert m.confidence is None


def test_create_summary_memory(db_session):
    doc = _make_document(db_session)

    m = _make_memory(
        db_session,
        content="Document A describes the system architecture.",
        memory_type=MemoryType.SUMMARY,
        document_id=doc.id,
        chunk_index=None,   # document-level, no specific chunk
        confidence=0.8,
    )

    assert m.memory_type == MemoryType.SUMMARY
    assert m.source_document_id == doc.id
    assert m.source_chunk_index is None


# ---------------------------------------------------------------------------
# Confidence constraints
# ---------------------------------------------------------------------------

def test_confidence_zero_accepted(db_session):
    m = _make_memory(db_session, confidence=0.0)
    assert m.confidence == 0.0


def test_confidence_one_accepted(db_session):
    m = _make_memory(db_session, confidence=1.0)
    assert m.confidence == 1.0


def test_confidence_below_zero_rejected(db_session):
    with pytest.raises(IntegrityError):
        _make_memory(db_session, confidence=-0.01)


def test_confidence_above_one_rejected(db_session):
    with pytest.raises(IntegrityError):
        _make_memory(db_session, confidence=1.01)


# ---------------------------------------------------------------------------
# Source consistency constraints
# ---------------------------------------------------------------------------

def test_negative_chunk_index_rejected(db_session):
    doc = _make_document(db_session)

    with pytest.raises(IntegrityError):
        _make_memory(db_session, document_id=doc.id, chunk_index=-1)


def test_chunk_index_without_document_rejected(db_session):
    """A chunk index with no document ID is meaningless."""
    with pytest.raises(IntegrityError):
        _make_memory(db_session, document_id=None, chunk_index=0)


def test_document_without_chunk_index_allowed(db_session):
    """Document-level source is valid."""
    doc = _make_document(db_session)
    m = _make_memory(db_session, document_id=doc.id, chunk_index=None)
    assert m.source_document_id == doc.id
    assert m.source_chunk_index is None


# ---------------------------------------------------------------------------
# SET NULL cascade — document deletion
# ---------------------------------------------------------------------------

def test_delete_source_document_nullifies_source_id(db_session):
    """Deleting a source document nulls the memory's source_document_id
    but keeps the memory itself. Verifies Postgres SET NULL behavior."""
    doc = _make_document(db_session)
    m = _make_memory(db_session, document_id=doc.id, chunk_index=0)

    memory_id = m.id
    doc_id = doc.id

    db_session.delete(doc)
    db_session.commit()

    # Document gone
    assert db_session.get(Document, doc_id) is None

    # Memory survives
    db_session.expire_all()
    reloaded = db_session.get(Memory, memory_id)
    assert reloaded is not None
    assert reloaded.source_document_id is None
    assert reloaded.content == "A memory."
    assert reloaded.active is True


# ---------------------------------------------------------------------------
# SET NULL cascade — superseded_by
# ---------------------------------------------------------------------------

def test_delete_superseded_memory_nullifies_superseded_by(db_session):
    """Deleting the memory that superseded another nulls the reference,
    preserving the superseded memory but severing the link."""
    old_m = _make_memory(db_session, content="Old content.")
    new_m = _make_memory(db_session, content="New content.")

    # Manually supersede (service will do this atomically later).
    old_m.active = False
    old_m.superseded_by = new_m.id
    db_session.commit()

    old_id = old_m.id
    new_id = new_m.id

    # Delete the newer memory.
    db_session.delete(new_m)
    db_session.commit()

    # The old memory survives, superseded_by is NULL.
    db_session.expire_all()
    reloaded = db_session.get(Memory, old_id)
    assert reloaded is not None
    assert reloaded.superseded_by is None
    assert reloaded.active is False


# ---------------------------------------------------------------------------
# Self-referential relationships
# ---------------------------------------------------------------------------

def test_superseded_by_memory_navigation(db_session):
    old_m = _make_memory(db_session, content="Old.")
    new_m = _make_memory(db_session, content="New.")

    old_m.active = False
    old_m.superseded_by = new_m.id
    db_session.commit()

    db_session.expire_all()

    old_reloaded = db_session.get(Memory, old_m.id)
    assert old_reloaded.superseded_by_memory is not None
    assert old_reloaded.superseded_by_memory.id == new_m.id
    assert old_reloaded.superseded_by_memory.content == "New."


def test_supersedes_reverse_navigation(db_session):
    old_m = _make_memory(db_session, content="Old.")
    new_m = _make_memory(db_session, content="New.")

    old_m.active = False
    old_m.superseded_by = new_m.id
    db_session.commit()

    db_session.expire_all()

    new_reloaded = db_session.get(Memory, new_m.id)
    assert len(new_reloaded.supersedes) == 1
    assert new_reloaded.supersedes[0].id == old_m.id
    assert new_reloaded.supersedes[0].content == "Old."


# ---------------------------------------------------------------------------
# source_document relationship
# ---------------------------------------------------------------------------

def test_source_document_navigation(db_session):
    doc = _make_document(db_session)
    m = _make_memory(db_session, document_id=doc.id, chunk_index=2)

    db_session.expire_all()
    reloaded = db_session.get(Memory, m.id)
    assert reloaded.source_document is not None
    assert reloaded.source_document.id == doc.id
    assert reloaded.source_document.title == "Doc"