from unittest.mock import patch

import pytest

from app.core.config import settings
from app.models.memory import Memory, MemoryType
from app.services.memory_persistence import create_memory
from app.services.memory_retrieval import search_memories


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
    """Unit vector with 1.0 at `index`, 0.0 elsewhere."""
    v = [0.0] * dim
    v[index] = 1.0
    return v


def _embed_with_vector(memory: Memory, vec: list[float], model: str) -> None:
    """Set the embedding manually (bypasses embed_memory for deterministic vectors)."""
    memory.embedding = vec
    memory.embedding_model = model


# ===========================================================================
# Empty / basic
# ===========================================================================

def test_empty_database_returns_empty(db_session):
    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(),
    ):
        results = search_memories(db_session, "query")

    assert results == []


def test_query_embedding_is_generated(db_session):
    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(),
    ) as mock_embed:
        search_memories(db_session, "my query")

    mock_embed.assert_called_once()
    assert mock_embed.call_args[0][0] == "my query"


def test_query_embedding_happens_before_filtering(db_session):
    """Even if no memories match, the query is embedded first.
    This verifies the ordering of operations: embed, then query."""
    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(),
    ) as mock_embed:
        results = search_memories(db_session, "query")

    assert results == []
    mock_embed.assert_called_once()


# ===========================================================================
# Single match
# ===========================================================================

def test_single_matching_memory(db_session):
    m = _make_memory(db_session, content="PostgreSQL is used.")
    _embed_with_vector(m, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query")

    assert len(results) == 1
    mem, dist = results[0]
    assert mem.id == m.id
    assert dist == pytest.approx(0.0, abs=1e-6)


# ===========================================================================
# Multiple sorted by distance
# ===========================================================================

def test_memories_sorted_by_distance(db_session):
    m_identical = _make_memory(db_session, content="Identical.")
    _embed_with_vector(m_identical, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    m_orthogonal = _make_memory(db_session, content="Orthogonal.")
    _embed_with_vector(m_orthogonal, _unit_vector(index=1), settings.EMBEDDING_MODEL)

    middle_vec = [0.0] * 768
    middle_vec[0] = 1.0
    middle_vec[1] = 1.0
    m_middle = _make_memory(db_session, content="Middle.")
    _embed_with_vector(m_middle, middle_vec, settings.EMBEDDING_MODEL)

    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query", limit=10)

    assert len(results) == 3
    assert [r[0].id for r in results] == [
        m_identical.id,
        m_middle.id,
        m_orthogonal.id,
    ]
    assert results[0][1] < results[1][1] < results[2][1]


# ===========================================================================
# Tiebreaking
# ===========================================================================

def test_equal_distances_tiebroken_by_id(db_session):
    """Memories with identical distance are ordered by Memory.id ascending."""
    memories = []
    for i in range(3):
        m = _make_memory(db_session, content=f"Same vector {i}.")
        _embed_with_vector(m, _unit_vector(index=0), settings.EMBEDDING_MODEL)
        memories.append(m)
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query", limit=10)

    returned_ids = [m.id for m, _ in results]
    assert returned_ids == sorted(returned_ids)
    assert returned_ids == [m.id for m in memories]


# ===========================================================================
# Inactive exclusion
# ===========================================================================

def test_inactive_memories_excluded(db_session):
    active = _make_memory(db_session, content="Active.")
    _embed_with_vector(active, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    inactive = _make_memory(db_session, content="Inactive.")
    _embed_with_vector(inactive, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    inactive.active = False
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query")

    assert len(results) == 1
    assert results[0][0].id == active.id


# ===========================================================================
# User isolation
# ===========================================================================

def test_user_id_none_returns_only_null_scope(db_session):
    null_scope = _make_memory(db_session, content="Null scope.", user_id=None)
    _embed_with_vector(null_scope, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    user_5 = _make_memory(db_session, content="User 5.", user_id=5)
    _embed_with_vector(user_5, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query")

    result_ids = {m.id for m, _ in results}
    assert result_ids == {null_scope.id}
    assert user_5.id not in result_ids


def test_user_id_specific_filters_correctly(db_session):
    user_5 = _make_memory(db_session, content="User 5.", user_id=5)
    _embed_with_vector(user_5, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    user_7 = _make_memory(db_session, content="User 7.", user_id=7)
    _embed_with_vector(user_7, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    null_scope = _make_memory(db_session, content="Null.", user_id=None)
    _embed_with_vector(null_scope, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query", user_id=5)

    assert len(results) == 1
    assert results[0][0].id == user_5.id


# ===========================================================================
# Memory type filter
# ===========================================================================

def test_memory_type_filter(db_session):
    fact = _make_memory(db_session, content="Fact.", memory_type=MemoryType.FACT)
    _embed_with_vector(fact, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    pref = _make_memory(db_session, content="Pref.", memory_type=MemoryType.PREFERENCE)
    _embed_with_vector(pref, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query", memory_type=MemoryType.FACT)

    assert len(results) == 1
    assert results[0][0].id == fact.id


# ===========================================================================
# Embedding model filtering
# ===========================================================================

def test_embedding_model_filter_excludes_other_models(db_session):
    current = _make_memory(db_session, content="Current model.")
    _embed_with_vector(current, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    old = _make_memory(db_session, content="Old model.")
    _embed_with_vector(old, _unit_vector(index=0), "old-model:v1")
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query")

    assert len(results) == 1
    assert results[0][0].id == current.id


def test_embedding_model_explicit_override(db_session):
    old = _make_memory(db_session, content="Old model.")
    _embed_with_vector(old, _unit_vector(index=0), "old-model:v1")
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ) as mock_embed:
        results = search_memories(db_session, "query", embedding_model="old-model:v1")

    assert mock_embed.call_args.kwargs["model"] == "old-model:v1"
    assert len(results) == 1
    assert results[0][0].id == old.id


def test_memories_without_embeddings_excluded(db_session):
    embedded = _make_memory(db_session, content="Embedded.")
    _embed_with_vector(embedded, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    unembedded = _make_memory(db_session, content="Not embedded.")
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query")

    assert len(results) == 1
    assert results[0][0].id == embedded.id


def test_query_embedding_uses_same_model_as_filter(db_session):
    """The model passed to generate_embedding matches the DB filter."""
    m = _make_memory(db_session, content="Custom model memory.")
    _embed_with_vector(m, _unit_vector(index=0), "custom-model:v1")
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ) as mock_embed:
        search_memories(db_session, "query", embedding_model="custom-model:v1")

    assert mock_embed.call_args.kwargs["model"] == "custom-model:v1"


# ===========================================================================
# Max distance filtering
# ===========================================================================

def test_max_distance_filters_results(db_session):
    close = _make_memory(db_session, content="Close.")
    _embed_with_vector(close, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    far = _make_memory(db_session, content="Far.")
    _embed_with_vector(far, _unit_vector(index=1), settings.EMBEDDING_MODEL)

    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query", max_distance=0.5)

    assert len(results) == 1
    assert results[0][0].id == close.id


def test_max_distance_none_includes_all(db_session):
    close = _make_memory(db_session, content="Close.")
    _embed_with_vector(close, _unit_vector(index=0), settings.EMBEDDING_MODEL)

    far = _make_memory(db_session, content="Far.")
    _embed_with_vector(far, _unit_vector(index=1), settings.EMBEDDING_MODEL)

    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query", max_distance=None)

    assert len(results) == 2


# ===========================================================================
# Limit handling
# ===========================================================================

def test_limit_respected(db_session):
    for i in range(5):
        m = _make_memory(db_session, content=f"M{i}.")
        _embed_with_vector(m, _unit_vector(index=i), settings.EMBEDDING_MODEL)
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query", limit=3)

    assert len(results) == 3


def test_limit_default_is_ten(db_session):
    for i in range(15):
        m = _make_memory(db_session, content=f"M{i}.")
        _embed_with_vector(m, _unit_vector(index=i), settings.EMBEDDING_MODEL)
    db_session.flush()

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        results = search_memories(db_session, "query")

    assert len(results) == 10


# ===========================================================================
# Input validation
# ===========================================================================

def test_empty_query_rejected(db_session):
    with pytest.raises(ValueError, match="query"):
        search_memories(db_session, "")


def test_whitespace_query_rejected(db_session):
    with pytest.raises(ValueError, match="query"):
        search_memories(db_session, "   \n\t ")


def test_zero_limit_rejected(db_session):
    with pytest.raises(ValueError, match="limit"):
        search_memories(db_session, "query", limit=0)


def test_negative_limit_rejected(db_session):
    with pytest.raises(ValueError, match="limit"):
        search_memories(db_session, "query", limit=-1)


def test_bool_limit_rejected(db_session):
    """Booleans pass isinstance(True, int) but are not valid limits."""
    with pytest.raises(ValueError, match="limit"):
        search_memories(db_session, "query", limit=True)

    with pytest.raises(ValueError, match="limit"):
        search_memories(db_session, "query", limit=False)


def test_float_limit_rejected(db_session):
    """Floats are not valid limits, even if integral."""
    with pytest.raises(ValueError, match="limit"):
        search_memories(db_session, "query", limit=1.5)   # type: ignore[arg-type]

    with pytest.raises(ValueError, match="limit"):
        search_memories(db_session, "query", limit=10.0)  # type: ignore[arg-type]


def test_negative_max_distance_rejected(db_session):
    with pytest.raises(ValueError, match="max_distance"):
        search_memories(db_session, "query", max_distance=-0.1)


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "-inf"],
)
def test_nonfinite_max_distance_rejected(db_session, bad_value):
    """max_distance must be finite — reject NaN and infinities."""
    with pytest.raises(ValueError, match="max_distance"):
        search_memories(db_session, "query", max_distance=bad_value)


# ===========================================================================
# Ollama error propagation
# ===========================================================================

def test_ollama_unavailable_propagates(db_session):
    from app.services.errors import OllamaUnavailableError

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        side_effect=OllamaUnavailableError("down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            search_memories(db_session, "query")


def test_ollama_bad_response_propagates(db_session):
    from app.services.errors import OllamaBadResponseError

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        side_effect=OllamaBadResponseError("garbage"),
    ):
        with pytest.raises(OllamaBadResponseError):
            search_memories(db_session, "query")


# ===========================================================================
# Transaction safety
# ===========================================================================

def test_search_does_not_modify_state(db_session):
    m = _make_memory(db_session, content="Untouched.")
    _embed_with_vector(m, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    db_session.flush()

    original_active = m.active
    original_embedding = list(m.embedding) if m.embedding else None
    original_model = m.embedding_model

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        search_memories(db_session, "query")

    db_session.refresh(m)
    assert m.active == original_active
    assert m.embedding == original_embedding
    assert m.embedding_model == original_model


def test_search_does_not_commit(db_session):
    m = _make_memory(db_session, content="Rollback target.")
    _embed_with_vector(m, _unit_vector(index=0), settings.EMBEDDING_MODEL)
    db_session.flush()
    m_id = m.id

    with patch(
        "app.services.memory_retrieval.generate_embedding",
        return_value=_unit_vector(index=0),
    ):
        search_memories(db_session, "query")

    db_session.rollback()
    assert db_session.get(Memory, m_id) is None