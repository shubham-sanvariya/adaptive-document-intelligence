import pytest

from app.models import Document
from app.models.memory import Memory, MemoryType
from app.services.memory_persistence import create_memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_document(db_session, title: str = "Doc") -> Document:
    doc = Document(title=title, content="content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------

def test_create_fact_memory(db_session):
    doc = _make_document(db_session)

    memory = create_memory(
        db_session,
        content="The project uses PostgreSQL.",
        memory_type=MemoryType.FACT,
        source_document_id=doc.id,
        source_chunk_index=0,
        confidence=0.95,
    )

    assert memory.id is not None
    assert memory.content == "The project uses PostgreSQL."
    assert memory.memory_type == MemoryType.FACT
    assert memory.source_document_id == doc.id
    assert memory.source_chunk_index == 0
    assert memory.confidence == 0.95
    assert memory.active is True
    assert memory.superseded_by is None
    assert memory.user_id is None
    assert memory.created_at is not None
    assert memory.updated_at is not None


def test_create_preference_memory_without_source(db_session):
    memory = create_memory(
        db_session,
        content="Prefer concise technical explanations.",
        memory_type=MemoryType.PREFERENCE,
    )

    assert memory.id is not None
    assert memory.memory_type == MemoryType.PREFERENCE
    assert memory.source_document_id is None
    assert memory.source_chunk_index is None
    assert memory.confidence is None


def test_create_summary_memory_document_only_source(db_session):
    doc = _make_document(db_session)

    memory = create_memory(
        db_session,
        content="Document A describes the system architecture.",
        memory_type=MemoryType.SUMMARY,
        source_document_id=doc.id,
        source_chunk_index=None,
        confidence=0.8,
    )

    assert memory.source_document_id == doc.id
    assert memory.source_chunk_index is None
    assert memory.confidence == 0.8


# ---------------------------------------------------------------------------
# Content type and normalization
# ---------------------------------------------------------------------------

def test_non_string_content_rejected(db_session):
    with pytest.raises(ValueError, match="content must be a string"):
        create_memory(
            db_session,
            content=None,   # type: ignore[arg-type]
            memory_type=MemoryType.FACT,
        )


def test_integer_content_rejected(db_session):
    with pytest.raises(ValueError, match="content must be a string"):
        create_memory(
            db_session,
            content=42,   # type: ignore[arg-type]
            memory_type=MemoryType.FACT,
        )


def test_empty_content_rejected(db_session):
    with pytest.raises(ValueError, match="content"):
        create_memory(
            db_session,
            content="",
            memory_type=MemoryType.FACT,
        )


def test_whitespace_only_content_rejected(db_session):
    with pytest.raises(ValueError, match="content"):
        create_memory(
            db_session,
            content="   \n\t ",
            memory_type=MemoryType.FACT,
        )


def test_content_is_stripped(db_session):
    memory = create_memory(
        db_session,
        content="  Content with surrounding whitespace.  ",
        memory_type=MemoryType.FACT,
    )
    assert memory.content == "Content with surrounding whitespace."


# ---------------------------------------------------------------------------
# Memory type validation
# ---------------------------------------------------------------------------

def test_string_memory_type_rejected(db_session):
    with pytest.raises(ValueError, match="memory_type"):
        create_memory(
            db_session,
            content="Valid content.",
            memory_type="fact",   # type: ignore[arg-type]
        )


def test_none_memory_type_rejected(db_session):
    with pytest.raises(ValueError, match="memory_type"):
        create_memory(
            db_session,
            content="Valid content.",
            memory_type=None,   # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Confidence validation
# ---------------------------------------------------------------------------

def test_confidence_is_optional(db_session):
    memory = create_memory(
        db_session,
        content="No confidence.",
        memory_type=MemoryType.FACT,
    )
    assert memory.confidence is None


def test_confidence_zero_accepted(db_session):
    memory = create_memory(
        db_session,
        content="Zero confidence.",
        memory_type=MemoryType.FACT,
        confidence=0.0,
    )
    assert memory.confidence == 0.0


def test_confidence_one_accepted(db_session):
    memory = create_memory(
        db_session,
        content="Full confidence.",
        memory_type=MemoryType.FACT,
        confidence=1.0,
    )
    assert memory.confidence == 1.0


def test_confidence_below_zero_rejected(db_session):
    with pytest.raises(ValueError, match="confidence"):
        create_memory(
            db_session,
            content="Bad confidence.",
            memory_type=MemoryType.FACT,
            confidence=-0.01,
        )


def test_confidence_above_one_rejected(db_session):
    with pytest.raises(ValueError, match="confidence"):
        create_memory(
            db_session,
            content="Bad confidence.",
            memory_type=MemoryType.FACT,
            confidence=1.01,
        )


# ---------------------------------------------------------------------------
# Source validation
# ---------------------------------------------------------------------------

def test_chunk_index_without_document_rejected(db_session):
    with pytest.raises(ValueError, match="source_chunk_index"):
        create_memory(
            db_session,
            content="Invalid source.",
            memory_type=MemoryType.FACT,
            source_chunk_index=0,   # no document_id
        )


def test_negative_chunk_index_rejected(db_session):
    doc = _make_document(db_session)

    with pytest.raises(ValueError, match="non-negative"):
        create_memory(
            db_session,
            content="Invalid source.",
            memory_type=MemoryType.FACT,
            source_document_id=doc.id,
            source_chunk_index=-1,
        )


# ---------------------------------------------------------------------------
# Default state
# ---------------------------------------------------------------------------

def test_new_memory_is_active_and_unsuperseded(db_session):
    memory = create_memory(
        db_session,
        content="Fresh memory.",
        memory_type=MemoryType.FACT,
    )

    assert memory.active is True
    assert memory.superseded_by is None


# ---------------------------------------------------------------------------
# Transaction behavior
# ---------------------------------------------------------------------------

def test_create_memory_flushes_to_populate_id(db_session):
    """The flush inside create_memory populates id and timestamps."""
    memory = create_memory(
        db_session,
        content="Content.",
        memory_type=MemoryType.FACT,
    )

    assert memory.id is not None
    assert memory.created_at is not None
    assert memory.updated_at is not None


def test_create_memory_does_not_commit(db_session):
    """After create_memory, a rollback must undo the insert.

    This proves the service uses flush(), not commit(). A commit would
    persist the row even after rollback.
    """
    memory = create_memory(
        db_session,
        content="Will be rolled back.",
        memory_type=MemoryType.FACT,
    )
    memory_id = memory.id
    assert memory_id is not None

    db_session.rollback()

    # A fresh query — no reliance on the identity map.
    assert db_session.get(Memory, memory_id) is None


def test_create_memory_does_not_commit_verified_with_fresh_session(
    db_session, test_engine
):
    """Stronger version: verify from a fresh session that the row is gone.

    The session's identity map can retain objects after rollback; a
    fresh session on the same connection pool sees only committed data.
    """
    from sqlalchemy.orm import Session

    memory = create_memory(
        db_session,
        content="Rolled back.",
        memory_type=MemoryType.FACT,
    )
    memory_id = memory.id
    assert memory_id is not None

    db_session.rollback()

    # Query from a separate session that shares the same test DB connection
    # pool. It sees only committed rows — the rollback has undone everything.
    with Session(bind=test_engine) as fresh:
        assert fresh.get(Memory, memory_id) is None