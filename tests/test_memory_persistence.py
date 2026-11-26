import pytest

from app.models import Document
from app.models.memory import Memory, MemoryType
from app.services.memory_persistence import create_memory, get_active_memories, supersede_memory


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

def _make_memory_via_service(
    db_session,
    *,
    content: str,
    memory_type=MemoryType.FACT,
    user_id: int | None = None,
    confidence: float | None = 0.9,
) -> Memory:
    """Create a memory via the service, with optional manual active/inactive."""
    return create_memory(
        db_session,
        content=content,
        memory_type=memory_type,
        user_id=user_id,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# get_active_memories — empty and basic cases
# ---------------------------------------------------------------------------

def test_get_active_memories_empty_db(db_session):
    assert get_active_memories(db_session) == []


def test_get_active_memories_returns_active_only(db_session):
    m1 = _make_memory_via_service(db_session, content="Active 1.")
    m2 = _make_memory_via_service(db_session, content="Active 2.")
    inactive = _make_memory_via_service(db_session, content="Will be inactive.")
    inactive.active = False
    db_session.flush()

    result = get_active_memories(db_session)

    result_ids = {m.id for m in result}
    assert result_ids == {m1.id, m2.id}
    assert inactive.id not in result_ids


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------

def test_get_active_memories_ordered_newest_first(db_session):
    m1 = _make_memory_via_service(db_session, content="First created.")
    m2 = _make_memory_via_service(db_session, content="Second created.")
    m3 = _make_memory_via_service(db_session, content="Third created.")

    result = get_active_memories(db_session)

    # Newest first: m3, m2, m1.
    assert [m.id for m in result] == [m3.id, m2.id, m1.id]


def test_get_active_memories_tiebreaker_on_id(db_session):
    # Create memories in a way that forces identical created_at.
    # Explicitly set created_at to the same value to test id tiebreaker.
    from datetime import datetime, timezone

    fixed_time = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)

    m1 = _make_memory_via_service(db_session, content="One.")
    m1.created_at = fixed_time
    m2 = _make_memory_via_service(db_session, content="Two.")
    m2.created_at = fixed_time
    db_session.flush()

    result = get_active_memories(db_session)

    # Same created_at → id DESC → m2 (higher id) first.
    assert [m.id for m in result] == [m2.id, m1.id]


# ---------------------------------------------------------------------------
# user_id filtering — the critical semantic
# ---------------------------------------------------------------------------

def test_get_active_memories_user_id_none_filters_to_null_scope(db_session):
    """user_id=None means NULL scope, not "no filter"."""
    null_user = _make_memory_via_service(db_session, content="Null user.", user_id=None)
    user_5 = _make_memory_via_service(db_session, content="User 5.", user_id=5)

    result = get_active_memories(db_session)   # user_id=None by default

    result_ids = {m.id for m in result}
    assert null_user.id in result_ids
    assert user_5.id not in result_ids


def test_get_active_memories_user_id_filter(db_session):
    null_user = _make_memory_via_service(db_session, content="Null user.", user_id=None)
    user_5 = _make_memory_via_service(db_session, content="User 5.", user_id=5)
    user_7 = _make_memory_via_service(db_session, content="User 7.", user_id=7)

    result = get_active_memories(db_session, user_id=5)

    result_ids = {m.id for m in result}
    assert user_5.id in result_ids
    assert null_user.id not in result_ids
    assert user_7.id not in result_ids


# ---------------------------------------------------------------------------
# memory_type filtering
# ---------------------------------------------------------------------------

def test_get_active_memories_memory_type_filter(db_session):
    fact = _make_memory_via_service(
        db_session, content="A fact.", memory_type=MemoryType.FACT,
    )
    pref = _make_memory_via_service(
        db_session, content="A preference.", memory_type=MemoryType.PREFERENCE,
    )

    facts = get_active_memories(db_session, memory_type=MemoryType.FACT)

    result_ids = {m.id for m in facts}
    assert fact.id in result_ids
    assert pref.id not in result_ids


def test_get_active_memories_combined_filters(db_session):
    target = _make_memory_via_service(
        db_session, content="Target.", memory_type=MemoryType.FACT, user_id=5,
    )
    wrong_type = _make_memory_via_service(
        db_session, content="Wrong type.", memory_type=MemoryType.PREFERENCE, user_id=5,
    )
    wrong_user = _make_memory_via_service(
        db_session, content="Wrong user.", memory_type=MemoryType.FACT, user_id=7,
    )

    result = get_active_memories(db_session, user_id=5, memory_type=MemoryType.FACT)

    result_ids = {m.id for m in result}
    assert target.id in result_ids
    assert wrong_type.id not in result_ids
    assert wrong_user.id not in result_ids


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------

def test_get_active_memories_limit(db_session):
    for i in range(5):
        _make_memory_via_service(db_session, content=f"Memory {i}.")

    result = get_active_memories(db_session, limit=3)

    assert len(result) == 3


def test_get_active_memories_offset(db_session):
    for i in range(5):
        _make_memory_via_service(db_session, content=f"Memory {i}.")

    first_page = get_active_memories(db_session, limit=2, offset=0)
    second_page = get_active_memories(db_session, limit=2, offset=2)

    assert len(first_page) == 2
    assert len(second_page) == 2
    assert {m.id for m in first_page}.isdisjoint({m.id for m in second_page})


def test_get_active_memories_offset_beyond_total_returns_empty(db_session):
    _make_memory_via_service(db_session, content="Only one.")

    result = get_active_memories(db_session, offset=100)

    assert result == []


def test_get_active_memories_pagination_is_stable(db_session):
    """Successive pages with the same limit+offset return identical results."""
    for i in range(5):
        _make_memory_via_service(db_session, content=f"Memory {i}.")

    page1_first = [m.id for m in get_active_memories(db_session, limit=2, offset=0)]
    page1_second = [m.id for m in get_active_memories(db_session, limit=2, offset=0)]

    assert page1_first == page1_second


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_get_active_memories_invalid_limit_raises(db_session):
    with pytest.raises(ValueError, match="limit"):
        get_active_memories(db_session, limit=0)

    with pytest.raises(ValueError, match="limit"):
        get_active_memories(db_session, limit=-1)


def test_get_active_memories_invalid_offset_raises(db_session):
    with pytest.raises(ValueError, match="offset"):
        get_active_memories(db_session, offset=-1)


# ---------------------------------------------------------------------------
# Transaction safety
# ---------------------------------------------------------------------------

def test_get_active_memories_does_not_modify_state(db_session):
    m = _make_memory_via_service(db_session, content="Untouched.")

    get_active_memories(db_session)

    # Memory unchanged.
    db_session.refresh(m)
    assert m.active is True
    assert m.superseded_by is None


def test_get_active_memories_does_not_commit_pending_changes(db_session):
    """Retrieval must not commit pending changes made before the call."""
    m = _make_memory_via_service(db_session, content="Original.")

    # Modify before calling — pending in the session.
    m.content = "Modified content."

    # Call the retrieval function.
    result = get_active_memories(db_session)

    # Roll back — both the modification AND the original insert should be gone.
    db_session.rollback()

    from sqlalchemy import select as sa_select
    remaining = list(
        db_session.scalars(sa_select(Memory)).all()
    )
    assert remaining == []

def _make_memory(
    db_session,
    *,
    content: str = "Memory.",
    user_id: int | None = None,
) -> Memory:
    return create_memory(
        db_session,
        content=content,
        memory_type=MemoryType.FACT,
        user_id=user_id,
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_supersede_happy_path(db_session):
    old = _make_memory(db_session, content="Old.")
    new = _make_memory(db_session, content="New.")

    returned_old, returned_new = supersede_memory(
        db_session,
        old_memory_id=old.id,
        new_memory_id=new.id,
    )

    assert returned_old is old
    assert returned_new is new
    assert old.active is False
    assert old.superseded_by == new.id
    assert new.active is True
    assert new.superseded_by is None


def test_supersede_preserves_chain(db_session):
    """A → B → C: A continues to point to B, not C."""
    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    c = _make_memory(db_session, content="C.")

    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)
    supersede_memory(db_session, old_memory_id=b.id, new_memory_id=c.id)

    db_session.refresh(a)
    db_session.refresh(b)
    db_session.refresh(c)

    assert a.active is False
    assert a.superseded_by == b.id  # points to B, not C
    assert b.active is False
    assert b.superseded_by == c.id
    assert c.active is True
    assert c.superseded_by is None


# ---------------------------------------------------------------------------
# Validation — nonexistent memories
# ---------------------------------------------------------------------------

def test_supersede_nonexistent_old_memory(db_session):
    new = _make_memory(db_session)

    with pytest.raises(ValueError, match="old memory 999999 not found"):
        supersede_memory(db_session, old_memory_id=999999, new_memory_id=new.id)


def test_supersede_nonexistent_new_memory(db_session):
    old = _make_memory(db_session)

    with pytest.raises(ValueError, match="new memory 999999 not found"):
        supersede_memory(db_session, old_memory_id=old.id, new_memory_id=999999)


# ---------------------------------------------------------------------------
# Validation — identical IDs
# ---------------------------------------------------------------------------

def test_supersede_identical_ids(db_session):
    m = _make_memory(db_session)

    with pytest.raises(ValueError, match="must be different"):
        supersede_memory(db_session, old_memory_id=m.id, new_memory_id=m.id)


# ---------------------------------------------------------------------------
# Validation — inactive memories
# ---------------------------------------------------------------------------

def test_supersede_old_already_inactive(db_session):
    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    c = _make_memory(db_session, content="C.")

    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)

    with pytest.raises(ValueError, match="already inactive"):
        supersede_memory(db_session, old_memory_id=a.id, new_memory_id=c.id)


def test_supersede_new_is_inactive(db_session):
    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    c = _make_memory(db_session, content="C.")

    # Make c inactive by superseding it with b... wait, that makes c the old.
    # Let's supersede a with b, then a is inactive.
    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)
    # Now a is inactive. Use a as the "new" target.
    with pytest.raises(ValueError, match="is inactive"):
        supersede_memory(db_session, old_memory_id=c.id, new_memory_id=a.id)


# ---------------------------------------------------------------------------
# Validation — cross-user
# ---------------------------------------------------------------------------

def test_supersede_cross_user_rejected(db_session):
    old = _make_memory(db_session, content="User 5.", user_id=5)
    new = _make_memory(db_session, content="User 7.", user_id=7)

    with pytest.raises(ValueError, match="cross-user"):
        supersede_memory(db_session, old_memory_id=old.id, new_memory_id=new.id)


def test_supersede_same_user_allowed(db_session):
    old = _make_memory(db_session, content="Old.", user_id=5)
    new = _make_memory(db_session, content="New.", user_id=5)

    supersede_memory(db_session, old_memory_id=old.id, new_memory_id=new.id)

    assert old.active is False
    assert old.superseded_by == new.id


def test_supersede_null_user_allowed(db_session):
    """NULL user scope can supersede within NULL scope."""
    old = _make_memory(db_session, content="Old.", user_id=None)
    new = _make_memory(db_session, content="New.", user_id=None)

    supersede_memory(db_session, old_memory_id=old.id, new_memory_id=new.id)

    assert old.active is False
    assert old.superseded_by == new.id


# ---------------------------------------------------------------------------
# Validation — cycles
# ---------------------------------------------------------------------------

def test_supersede_direct_cycle_rejected(db_session):
    """A → B; then attempting B → A is rejected (either by cycle check
    or by the "old must be active" rule; both prevent it)."""
    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")

    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)

    # Now B → A would create a cycle. But A is already inactive, so
    # the "old must be active" rule fires first with a clear message.
    # This test documents the behavior either way.
    with pytest.raises(ValueError):
        supersede_memory(db_session, old_memory_id=b.id, new_memory_id=a.id)


def test_supersede_long_chain_no_cycle(db_session):
    """A → B → C → D; no cycle, chain preserved."""
    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    c = _make_memory(db_session, content="C.")
    d = _make_memory(db_session, content="D.")

    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)
    supersede_memory(db_session, old_memory_id=b.id, new_memory_id=c.id)
    supersede_memory(db_session, old_memory_id=c.id, new_memory_id=d.id)

    db_session.refresh(a)
    db_session.refresh(b)
    db_session.refresh(c)
    db_session.refresh(d)

    assert a.superseded_by == b.id
    assert b.superseded_by == c.id
    assert c.superseded_by == d.id
    assert d.superseded_by is None


# ---------------------------------------------------------------------------
# Transaction behavior
# ---------------------------------------------------------------------------

def test_supersede_does_not_commit(db_session):
    old = _make_memory(db_session, content="Old.")
    new = _make_memory(db_session, content="New.")

    supersede_memory(db_session, old_memory_id=old.id, new_memory_id=new.id)
    old_id = old.id

    db_session.rollback()

    # Rollback undoes everything — including the memory inserts
    # (they were created in the same transaction) and the supersession.
    assert db_session.get(Memory, old_id) is None

def test_would_create_cycle_detects_existing_corruption(db_session):
    from sqlalchemy import text

    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    c = _make_memory(db_session, content="C.")

    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)
    supersede_memory(db_session, old_memory_id=b.id, new_memory_id=c.id)

    # Corrupt the chain directly.
    db_session.execute(
        text("UPDATE memories SET superseded_by = :a WHERE id = :c"),
        {"a": a.id, "c": c.id},
    )
    db_session.expire_all()   # ← force fresh reads

    d = _make_memory(db_session, content="D.")

    with pytest.raises(ValueError, match="cycle"):
        supersede_memory(db_session, old_memory_id=d.id, new_memory_id=c.id)

def test_would_create_cycle_max_hops_exceeded(db_session):
    from app.services.memory_persistence import _would_create_cycle

    memories = [_make_memory(db_session, content=f"M{i}.") for i in range(6)]

    for i in range(5):
        supersede_memory(
            db_session,
            old_memory_id=memories[i].id,
            new_memory_id=memories[i + 1].id,
        )

    with pytest.raises(ValueError, match="max_hops"):
        _would_create_cycle(
            db_session,
            old_memory_id=-1,
            new_memory_id=memories[0].id,
            max_hops=3,
        )


def test_supersede_does_not_commit_verified_with_fresh_session(
    db_session, test_engine
):
    """Verify via a fresh session that a rolled-back supersession is gone
    from the database, not just from the identity map."""
    from sqlalchemy.orm import Session

    old = _make_memory(db_session, content="Old.")
    new = _make_memory(db_session, content="New.")
    old_id = old.id
    new_id = new.id

    supersede_memory(db_session, old_memory_id=old.id, new_memory_id=new.id)

    # The update was applied in-session.
    assert old.active is False
    assert old.superseded_by == new.id

    db_session.rollback()

    # Fresh session sees no rows — the inserts and update were rolled back.
    with Session(bind=test_engine) as fresh:
        assert fresh.get(Memory, old_id) is None
        assert fresh.get(Memory, new_id) is None