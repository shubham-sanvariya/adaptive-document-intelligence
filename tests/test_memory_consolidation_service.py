from unittest.mock import patch

import pytest

from app.models.memory import Memory, MemoryType
from app.services.errors import OllamaUnavailableError
from app.services.memory_consolidation import (
    MemoryConsolidationDecision,
    MemoryRelation,
)
from app.services.memory_consolidation_service import (
    MemoryConsolidationResult,
    consolidate_memory,
)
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
    """Create a memory with no embedding (for candidates, which the
    consolidation service does not directly inspect)."""
    return create_memory(
        db_session,
        content=content,
        memory_type=memory_type,
        confidence=0.9,
        user_id=user_id,
    )


def _make_embedded_memory(
    db_session,
    *,
    content: str = "A memory.",
    memory_type: MemoryType = MemoryType.FACT,
    user_id: int | None = None,
) -> Memory:
    """Create a memory with an embedding and embedding_model set.

    Required for the new_memory argument of consolidate_memory — the
    precondition check rejects unembedded new memories.
    """
    m = create_memory(
        db_session,
        content=content,
        memory_type=memory_type,
        confidence=0.9,
        user_id=user_id,
    )
    m.embedding = [0.1] * 768
    m.embedding_model = "test-model"
    db_session.flush()
    return m


def _decision(
    candidate_index: int,
    relation: str,
    confidence: float = 0.9,
) -> MemoryConsolidationDecision:
    return MemoryConsolidationDecision(
        candidate_index=candidate_index,
        relation=MemoryRelation(relation),
        confidence=confidence,
        reasoning="test reasoning",
    )


# ===========================================================================
# New memory precondition validation
# ===========================================================================

def test_unflushed_memory_rejected(db_session):
    """Unflushed new_memory (no id) -> ValueError."""
    new_memory = Memory(
        content="Unflushed.",
        memory_type=MemoryType.FACT,
        active=True,
    )

    with pytest.raises(ValueError, match="flushed"):
        consolidate_memory(db_session, new_memory)


def test_inactive_new_memory_rejected(db_session):
    """Inactive new_memory -> ValueError."""
    new_memory = _make_memory(db_session)
    new_memory.embedding = [0.1] * 768
    new_memory.embedding_model = "test-model"
    new_memory.active = False
    db_session.flush()

    with pytest.raises(ValueError, match="inactive"):
        consolidate_memory(db_session, new_memory)


def test_unembedded_new_memory_rejected(db_session):
    """new_memory without an embedding -> ValueError."""
    new_memory = _make_memory(db_session)
    # embedding is None.

    with pytest.raises(ValueError, match="no embedding"):
        consolidate_memory(db_session, new_memory)


def test_missing_embedding_model_rejected(db_session):
    """new_memory with embedding but no model -> ValueError."""
    new_memory = _make_memory(db_session)
    new_memory.embedding = [0.1] * 768
    # embedding_model is None.

    with pytest.raises(ValueError, match="no embedding_model"):
        consolidate_memory(db_session, new_memory)


# ===========================================================================
# Threshold and limit validation
# ===========================================================================

def test_invalid_min_update_confidence_rejected(db_session):
    new_memory = _make_embedded_memory(db_session)

    for bad in [1.5, -0.1, float("nan"), float("inf"), True, "0.5"]:
        with pytest.raises(ValueError, match="min_update_confidence"):
            consolidate_memory(db_session, new_memory, min_update_confidence=bad)


def test_invalid_min_duplicate_confidence_rejected(db_session):
    new_memory = _make_embedded_memory(db_session)

    for bad in [1.5, -0.1, float("nan"), float("inf"), True, "0.5"]:
        with pytest.raises(ValueError, match="min_duplicate_confidence"):
            consolidate_memory(db_session, new_memory, min_duplicate_confidence=bad)


def test_invalid_max_candidates_rejected(db_session):
    new_memory = _make_embedded_memory(db_session)

    for bad in [0, -1, True, 1.5, "5"]:
        with pytest.raises(ValueError, match="max_candidates"):
            consolidate_memory(db_session, new_memory, max_candidates=bad)


# ===========================================================================
# Empty candidates — no LLM call, no action
# ===========================================================================

def test_no_candidates_returns_early(db_session):
    new_memory = _make_embedded_memory(db_session, content="New.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
    ) as mock_classify:
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is False
    assert result.superseded_memory_ids == []
    assert result.has_contradictions is False
    assert result.contradiction_count == 0
    mock_classify.assert_not_called()

    db_session.refresh(new_memory)
    assert new_memory.active is True


# ===========================================================================
# DUPLICATE — deactivate new memory
# ===========================================================================

def test_duplicate_deactivates_new_memory(db_session):
    existing = _make_memory(db_session, content="Existing.")
    new_memory = _make_embedded_memory(db_session, content="New.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(existing, 0.02)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "duplicate", 0.95)],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is True
    assert result.superseded_memory_ids == []
    assert result.has_contradictions is False

    db_session.refresh(new_memory)
    assert new_memory.active is False
    db_session.refresh(existing)
    assert existing.active is True


def test_duplicate_precedence_over_update(db_session):
    """When DUPLICATE and UPDATE are both present, DUPLICATE wins:
    new_memory is deactivated, and the UPDATE candidate is NOT superseded.
    """
    duplicate_candidate = _make_memory(db_session, content="Duplicate.")
    update_candidate = _make_memory(db_session, content="Update target.")
    new_memory = _make_embedded_memory(db_session, content="New.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(duplicate_candidate, 0.02), (update_candidate, 0.10)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[
            _decision(0, "duplicate", 0.95),
            _decision(1, "update", 0.90),   # would normally supersede
        ],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is True
    assert result.superseded_memory_ids == []

    db_session.refresh(new_memory)
    assert new_memory.active is False

    db_session.refresh(update_candidate)
    assert update_candidate.active is True
    assert update_candidate.superseded_by is None


def test_low_confidence_duplicate_ignored(db_session):
    """DUPLICATE below min_duplicate_confidence is ignored — the new
    memory stays active, no candidate is superseded."""
    candidate = _make_memory(db_session, content="Existing.")
    new_memory = _make_embedded_memory(db_session, content="New.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.05)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "duplicate", 0.50)],   # below 0.90
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is False
    assert result.superseded_memory_ids == []

    db_session.refresh(new_memory)
    db_session.refresh(candidate)
    assert new_memory.active is True
    assert candidate.active is True


def test_high_confidence_duplicate_still_deactivates(db_session):
    """DUPLICATE at or above min_duplicate_confidence still deactivates."""
    candidate = _make_memory(db_session, content="Existing.")
    new_memory = _make_embedded_memory(db_session, content="New.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.05)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "duplicate", 0.95)],   # above 0.90
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is True
    db_session.refresh(new_memory)
    assert new_memory.active is False


def test_low_confidence_duplicate_and_update_coexist(db_session):
    """Low-confidence DUPLICATE is ignored; UPDATE still applies."""
    dup_candidate = _make_memory(db_session, content="Maybe dup.")
    upd_candidate = _make_memory(db_session, content="Old version.")
    new_memory = _make_embedded_memory(db_session, content="New version.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(dup_candidate, 0.05), (upd_candidate, 0.08)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[
            _decision(0, "duplicate", 0.50),   # below threshold, ignored
            _decision(1, "update", 0.90),      # above threshold, applied
        ],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is False
    assert result.superseded_memory_ids == [upd_candidate.id]

    db_session.refresh(new_memory)
    db_session.refresh(dup_candidate)
    db_session.refresh(upd_candidate)
    assert new_memory.active is True
    assert dup_candidate.active is True
    assert upd_candidate.active is False


# ===========================================================================
# UPDATE — supersede candidates
# ===========================================================================

def test_high_confidence_update_supersedes_candidate(db_session):
    candidate = _make_memory(db_session, content="PostgreSQL 15.")
    new_memory = _make_embedded_memory(db_session, content="PostgreSQL 17.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.05)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "update", 0.90)],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is False
    assert result.superseded_memory_ids == [candidate.id]

    db_session.refresh(new_memory)
    db_session.refresh(candidate)
    assert new_memory.active is True
    assert candidate.active is False
    assert candidate.superseded_by == new_memory.id


def test_low_confidence_update_treated_as_complementary(db_session):
    """Below the threshold, UPDATE does not supersede — both preserved."""
    candidate = _make_memory(db_session, content="PostgreSQL 15.")
    new_memory = _make_embedded_memory(db_session, content="PostgreSQL 17.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.05)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "update", 0.50)],   # below 0.85
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is False
    assert result.superseded_memory_ids == []

    db_session.refresh(candidate)
    assert candidate.active is True
    assert candidate.superseded_by is None


def test_multiple_updates_all_superseded(db_session):
    c0 = _make_memory(db_session, content="PostgreSQL 14.")
    c1 = _make_memory(db_session, content="PostgreSQL 15.")
    new_memory = _make_embedded_memory(db_session, content="PostgreSQL 17.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(c0, 0.05), (c1, 0.08)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[
            _decision(0, "update", 0.90),
            _decision(1, "update", 0.88),
        ],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert set(result.superseded_memory_ids) == {c0.id, c1.id}

    db_session.refresh(c0)
    db_session.refresh(c1)
    db_session.refresh(new_memory)
    assert c0.active is False and c1.active is False
    assert c0.superseded_by == new_memory.id
    assert c1.superseded_by == new_memory.id
    assert new_memory.active is True


def test_mixed_update_and_complementary(db_session):
    """Only UPDATE candidates are superseded; COMPLEMENTARY are preserved."""
    update_c = _make_memory(db_session, content="PostgreSQL 15.")
    comp_c = _make_memory(db_session, content="PostgreSQL stores data.")
    new_memory = _make_embedded_memory(db_session, content="PostgreSQL 17.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(update_c, 0.05), (comp_c, 0.08)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[
            _decision(0, "update", 0.90),
            _decision(1, "complementary", 0.90),
        ],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.superseded_memory_ids == [update_c.id]

    db_session.refresh(update_c)
    db_session.refresh(comp_c)
    assert update_c.active is False
    assert comp_c.active is True


# ===========================================================================
# CONTRADICTION — preserved, flagged
# ===========================================================================

def test_contradiction_preserved_and_flagged(db_session):
    candidate = _make_memory(db_session, content="Uses PostgreSQL.")
    new_memory = _make_embedded_memory(db_session, content="Uses MySQL.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.10)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "contradiction", 0.90)],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.has_contradictions is True
    assert result.contradiction_count == 1
    assert result.superseded_memory_ids == []

    db_session.refresh(candidate)
    db_session.refresh(new_memory)
    assert candidate.active is True
    assert new_memory.active is True


def test_multiple_contradictions_counted(db_session):
    c0 = _make_memory(db_session, content="Uses PostgreSQL.")
    c1 = _make_memory(db_session, content="Uses MySQL.")
    new_memory = _make_embedded_memory(db_session, content="Uses MongoDB.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(c0, 0.10), (c1, 0.15)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[
            _decision(0, "contradiction", 0.85),
            _decision(1, "contradiction", 0.90),
        ],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.has_contradictions is True
    assert result.contradiction_count == 2


# ===========================================================================
# COMPLEMENTARY / UNRELATED — no action
# ===========================================================================

def test_complementary_preserves_both(db_session):
    candidate = _make_memory(db_session, content="Uses PostgreSQL.")
    new_memory = _make_embedded_memory(db_session, content="Stores data in PostgreSQL.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.08)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "complementary", 0.90)],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.duplicate is False
    assert result.superseded_memory_ids == []
    assert result.has_contradictions is False

    db_session.refresh(candidate)
    db_session.refresh(new_memory)
    assert candidate.active is True
    assert new_memory.active is True


def test_unrelated_preserves_both(db_session):
    candidate = _make_memory(db_session, content="PostgreSQL was developed at Berkeley.")
    new_memory = _make_embedded_memory(db_session, content="The app uses PostgreSQL.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.12)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "unrelated", 0.90)],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.superseded_memory_ids == []
    assert result.has_contradictions is False


# ===========================================================================
# Custom threshold
# ===========================================================================

def test_custom_min_update_confidence_applied(db_session):
    """A lower threshold allows a 0.70 update to supersede."""
    candidate = _make_memory(db_session, content="PostgreSQL 15.")
    new_memory = _make_embedded_memory(db_session, content="PostgreSQL 17.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.05)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "update", 0.70)],
    ):
        result = consolidate_memory(
            db_session, new_memory, min_update_confidence=0.65
        )

    assert result.superseded_memory_ids == [candidate.id]


# ===========================================================================
# Failure propagation
# ===========================================================================

def test_classification_failure_propagates(db_session):
    candidate = _make_memory(db_session, content="C.")
    new_memory = _make_embedded_memory(db_session, content="N.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.05)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        side_effect=OllamaUnavailableError("down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            consolidate_memory(db_session, new_memory)

    db_session.refresh(candidate)
    db_session.refresh(new_memory)
    assert candidate.active is True
    assert new_memory.active is True


def test_supersession_failure_propagates_and_rolls_back(db_session):
    """If the second supersession fails, the first is rolled back by the caller."""
    c0 = _make_memory(db_session, content="C0.")
    c1 = _make_memory(db_session, content="C1.")
    new_memory = _make_embedded_memory(db_session, content="N.")

    # Deactivate c1 so supersede_memory will raise on it.
    c1.active = False
    db_session.flush()

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(c0, 0.05), (c1, 0.08)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[
            _decision(0, "update", 0.90),
            _decision(1, "update", 0.90),
        ],
    ):
        with pytest.raises(ValueError, match="inactive"):
            consolidate_memory(db_session, new_memory)

    db_session.rollback()

    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []


# ===========================================================================
# No commit
# ===========================================================================

def test_does_not_commit(db_session):
    candidate = _make_memory(db_session, content="C.")
    new_memory = _make_embedded_memory(db_session, content="N.")

    with patch(
        "app.services.memory_consolidation_service.find_similar_memories",
        return_value=[(candidate, 0.05)],
    ), patch(
        "app.services.memory_consolidation_service.classify_memory_relationships",
        return_value=[_decision(0, "update", 0.90)],
    ):
        result = consolidate_memory(db_session, new_memory)

    assert result.superseded_memory_ids == [candidate.id]

    db_session.rollback()

    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []