from unittest.mock import patch

import pytest

from app.core.config import settings
from app.models.memory import Memory, MemoryType
from app.services.memory_deduplication import find_similar_memories
from app.services.memory_persistence import create_memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_memory(
    db_session,
    *,
    content: str = "A memory.",
    memory_type: MemoryType = MemoryType.FACT,
    user_id: int | None = None,
) -> Memory:
    return create_memory(
        db_session,
        content=content,
        memory_type=memory_type,
        confidence=0.9,
        user_id=user_id,
    )


def _unit_vector(dim: int = 768, index: int = 0) -> list[float]:
    v = [0.0] * dim
    v[index] = 1.0
    return v


def _embed(memory: Memory, vec: list[float], model: str) -> None:
    memory.embedding = vec
    memory.embedding_model = model


# ===========================================================================
# Validation — input memory state
# ===========================================================================

def test_unflushed_memory_rejected(db_session):
    """Unflushed memory (id is None) raises ValueError."""
    memory = Memory(
        content="Unflushed.",
        memory_type=MemoryType.FACT,
        active=True,
    )

    with pytest.raises(ValueError, match="flushed"):
        find_similar_memories(db_session, memory)


def test_missing_embedding_rejected(db_session):
    """Memory without an embedding raises ValueError."""
    memory = _make_memory(db_session, content="No embedding.")
    # embedding remains None.

    with pytest.raises(ValueError, match="no embedding"):
        find_similar_memories(db_session, memory)


def test_missing_embedding_model_rejected(db_session):
    """Embedding present but model missing raises ValueError."""
    memory = _make_memory(db_session, content="No model.")
    memory.embedding = _unit_vector()
    # embedding_model remains None.

    with pytest.raises(ValueError, match="no embedding_model"):
        find_similar_memories(db_session, memory)


def test_inactive_input_memory_rejected(db_session):
    """Passing an inactive (superseded) memory raises ValueError.

    Duplicate detection operates on active memories. An inactive memory
    has been superseded and should not spawn new candidates.
    """
    memory = _make_memory(db_session, content="Inactive.")
    _embed(memory, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    memory.active = False
    db_session.flush()

    with pytest.raises(ValueError, match="inactive"):
        find_similar_memories(db_session, memory)


def test_invalid_limit_rejected(db_session):
    """limit=0 or negative raises ValueError."""
    memory = _make_memory(db_session, content="Target.")
    _embed(memory, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    db_session.flush()

    with pytest.raises(ValueError, match="limit"):
        find_similar_memories(db_session, memory, limit=0)

    with pytest.raises(ValueError, match="limit"):
        find_similar_memories(db_session, memory, limit=-1)


def test_invalid_max_distance_rejected(db_session):
    """Negative max_distance raises ValueError."""
    memory = _make_memory(db_session, content="Target.")
    _embed(memory, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    db_session.flush()

    with pytest.raises(ValueError, match="max_distance"):
        find_similar_memories(db_session, memory, max_distance=-0.1)


# ===========================================================================
# Empty / no candidates
# ===========================================================================

def test_no_candidates_returns_empty(db_session):
    """Only the memory itself exists — no other memories to compare."""
    memory = _make_memory(db_session, content="Only memory.")
    _embed(memory, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    db_session.flush()

    result = find_similar_memories(db_session, memory)

    assert result == []


def test_dissimilar_memory_excluded(db_session):
    """Orthogonal vector (distance 1.0) is excluded by max_distance=0.15."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    orthogonal = _make_memory(db_session, content="Orthogonal.")
    _embed(orthogonal, _unit_vector(index=1), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target)

    assert result == []


# ===========================================================================
# Similar memory exists
# ===========================================================================

def test_similar_memory_returned(db_session):
    """A memory with the same vector is returned as a candidate."""
    target = _make_memory(db_session, content="PostgreSQL is used.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    duplicate = _make_memory(db_session, content="We use PostgreSQL.")
    _embed(duplicate, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target)

    assert len(result) == 1
    mem, dist = result[0]
    assert mem.id == duplicate.id
    assert dist == pytest.approx(0.0, abs=1e-6)


def test_multiple_candidates_sorted_by_distance(db_session):
    """Candidates are ordered by distance ascending (closest first)."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    close = _make_memory(db_session, content="Close.")
    _embed(close, _unit_vector(index=0), settings.EMBEDDING_MODEL)   # distance 0

    # Middle vector: distance ~0.293.
    middle_vec = [0.0] * 768
    middle_vec[0] = 1.0
    middle_vec[1] = 1.0
    middle = _make_memory(db_session, content="Middle.")
    _embed(middle, middle_vec, settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target, max_distance=0.5)

    assert len(result) == 2
    assert result[0][0].id == close.id
    assert result[1][0].id == middle.id
    assert result[0][1] < result[1][1]


# ===========================================================================
# Self exclusion
# ===========================================================================

def test_input_memory_itself_excluded(db_session):
    """The query memory is not returned, even though it would rank first."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    similar = _make_memory(db_session, content="Similar.")
    _embed(similar, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target)

    result_ids = {m.id for m, _ in result}
    assert target.id not in result_ids
    assert similar.id in result_ids


# ===========================================================================
# User isolation
# ===========================================================================

def test_different_users_excluded(db_session):
    """Memories belonging to other users are excluded."""
    target = _make_memory(db_session, content="Target.", user_id=5)
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    same_user = _make_memory(db_session, content="Same user.", user_id=5)
    _embed(same_user, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    different_user = _make_memory(db_session, content="Different user.", user_id=7)
    _embed(different_user, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target)

    result_ids = {m.id for m, _ in result}
    assert same_user.id in result_ids
    assert different_user.id not in result_ids


def test_null_user_scope_only(db_session):
    """user_id=None compares against NULL-scope memories only."""
    target = _make_memory(db_session, content="Null scope.", user_id=None)
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    null_scope = _make_memory(db_session, content="Other null.", user_id=None)
    _embed(null_scope, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    user_5 = _make_memory(db_session, content="User 5.", user_id=5)
    _embed(user_5, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target)

    result_ids = {m.id for m, _ in result}
    assert null_scope.id in result_ids
    assert user_5.id not in result_ids


# ===========================================================================
# Embedding model filtering
# ===========================================================================

def test_different_embedding_models_excluded(db_session):
    """Memories embedded with a different model are excluded."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), "nomic-embed-text")

    same_model = _make_memory(db_session, content="Same model.")
    _embed(same_model, _unit_vector(index=0), "nomic-embed-text")

    different_model = _make_memory(db_session, content="Different model.")
    _embed(different_model, _unit_vector(index=0), "other-embed:v1")

    db_session.flush()

    result = find_similar_memories(db_session, target)

    result_ids = {m.id for m, _ in result}
    assert same_model.id in result_ids
    assert different_model.id not in result_ids


# ===========================================================================
# Inactive candidates excluded
# ===========================================================================

def test_inactive_candidates_excluded(db_session):
    """Superseded (inactive) memories are not candidates."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    active = _make_memory(db_session, content="Active.")
    _embed(active, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    inactive = _make_memory(db_session, content="Inactive.")
    _embed(inactive, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    inactive.active = False

    db_session.flush()

    result = find_similar_memories(db_session, target)

    result_ids = {m.id for m, _ in result}
    assert active.id in result_ids
    assert inactive.id not in result_ids


# ===========================================================================
# Memory type independence
# ===========================================================================

def test_different_memory_types_still_eligible(db_session):
    """A FACT memory can be a duplicate of a PREFERENCE memory — type
    is not a filter for duplicate detection."""
    target = _make_memory(db_session, content="Target.", memory_type=MemoryType.FACT)
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    different_type = _make_memory(
        db_session, content="Similar pref.", memory_type=MemoryType.PREFERENCE,
    )
    _embed(different_type, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target)

    result_ids = {m.id for m, _ in result}
    assert different_type.id in result_ids


# ===========================================================================
# max_distance
# ===========================================================================

def test_max_distance_applied(db_session):
    """max_distance=0.1 excludes distance ~0.293 (middle vector)."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    close = _make_memory(db_session, content="Close.")
    _embed(close, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    middle_vec = [0.0] * 768
    middle_vec[0] = 1.0
    middle_vec[1] = 1.0
    middle = _make_memory(db_session, content="Middle.")
    _embed(middle, middle_vec, settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target, max_distance=0.1)

    result_ids = {m.id for m, _ in result}
    assert close.id in result_ids
    assert middle.id not in result_ids


def test_max_distance_none_returns_all_active(db_session):
    """max_distance=None includes orthogonal (distance 1.0) memories."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    orthogonal = _make_memory(db_session, content="Orthogonal.")
    _embed(orthogonal, _unit_vector(index=1), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target, max_distance=None)

    result_ids = {m.id for m, _ in result}
    assert orthogonal.id in result_ids


# ===========================================================================
# Limit
# ===========================================================================

def test_limit_respected(db_session):
    """At most `limit` candidates are returned (excluding the memory itself)."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    for i in range(10):
        m = _make_memory(db_session, content=f"Similar {i}.")
        _embed(m, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target, limit=3)

    assert len(result) == 3


def test_limit_plus_one_trick(db_session):
    """With target + exactly `limit` candidates, the limit+1 fetch
    compensates for excluding the target from the results."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    for i in range(3):
        m = _make_memory(db_session, content=f"Similar {i}.")
        _embed(m, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    result = find_similar_memories(db_session, target, limit=3)

    assert len(result) == 3


# ===========================================================================
# No side effects
# ===========================================================================

def test_database_state_unchanged(db_session):
    """Detection does not modify any memory (no auto-supersede)."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    similar = _make_memory(db_session, content="Similar.")
    _embed(similar, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    # Snapshot.
    similar_active = similar.active
    similar_superseded = similar.superseded_by
    target_active = target.active
    target_superseded = target.superseded_by

    find_similar_memories(db_session, target)

    db_session.refresh(target)
    db_session.refresh(similar)

    assert target.active == target_active
    assert target.superseded_by == target_superseded
    assert similar.active == similar_active
    assert similar.superseded_by == similar_superseded


def test_does_not_commit(db_session):
    """Detection must not commit."""
    target = _make_memory(db_session, content="Target.")
    _embed(target, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    db_session.flush()
    memory_id = target.id

    find_similar_memories(db_session, target)

    db_session.rollback()

    from sqlalchemy import select
    assert db_session.get(Memory, memory_id) is None