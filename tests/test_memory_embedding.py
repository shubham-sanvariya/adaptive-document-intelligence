from unittest.mock import patch

import pytest

from app.core.config import settings
from app.models.memory import Memory, MemoryType
from app.services.errors import OllamaUnavailableError
from app.services.memory_embedding import backfill_memory_embeddings, embed_memories, embed_memory
from app.services.memory_persistence import create_memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_memory(db_session, *, content: str = "A memory.") -> Memory:
    return create_memory(
        db_session,
        content=content,
        memory_type=MemoryType.FACT,
        confidence=0.9,
    )


def _fake_embedding(dim: int = 768) -> list[float]:
    return [0.1] * dim


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_embed_memory_sets_embedding_and_model(db_session):
    memory = _make_memory(db_session, content="The project uses PostgreSQL.")

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ):
        result = embed_memory(db_session, memory)

    assert result is memory
    assert memory.embedding is not None
    assert len(memory.embedding) == 768
    assert memory.embedding_model == settings.EMBEDDING_MODEL


def test_embed_memory_uses_custom_model(db_session):
    memory = _make_memory(db_session)

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        embed_memory(db_session, memory, model="custom-model:v1")

    # The custom model was passed to generate_embedding.
    mock_embed.assert_called_once_with("A memory.", model="custom-model:v1")
    # And stored on the memory.
    assert memory.embedding_model == "custom-model:v1"


def test_embed_memory_defaults_to_settings_model(db_session):
    memory = _make_memory(db_session)

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        embed_memory(db_session, memory)   # no model

    mock_embed.assert_called_once_with("A memory.", model=settings.EMBEDDING_MODEL)
    assert memory.embedding_model == settings.EMBEDDING_MODEL


def test_embed_memory_flushes(db_session):
    """After embed_memory, a rollback should undo the embedding update."""
    memory = _make_memory(db_session)
    memory_id = memory.id

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ):
        embed_memory(db_session, memory)

    # The embedding was flushed (visible in the session).
    assert memory.embedding is not None

    # Rollback undoes both the memory creation and the embedding.
    db_session.rollback()
    assert db_session.get(Memory, memory_id) is None


# ---------------------------------------------------------------------------
# Validation — unflushed memory
# ---------------------------------------------------------------------------

def test_embed_memory_unflushed_memory_rejected(db_session):
    memory = Memory(
        content="Not flushed.",
        memory_type=MemoryType.FACT,
        active=True,
    )
    # Not added, not flushed — memory.id is None.

    with pytest.raises(ValueError, match="flushed"):
        embed_memory(db_session, memory)


# ---------------------------------------------------------------------------
# Validation — already embedded
# ---------------------------------------------------------------------------

def test_embed_memory_already_embedded_rejected(db_session):
    memory = _make_memory(db_session)

    # First embedding.
    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ):
        embed_memory(db_session, memory)

    # Second embedding attempt should fail.
    with pytest.raises(ValueError, match="already has an embedding"):
        embed_memory(db_session, memory)


# ---------------------------------------------------------------------------
# Failure propagation
# ---------------------------------------------------------------------------

def test_embed_memory_ollama_failure_propagates(db_session):
    from app.services.errors import OllamaUnavailableError

    memory = _make_memory(db_session)

    with patch(
        "app.services.memory_embedding.generate_embedding",
        side_effect=OllamaUnavailableError("down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            embed_memory(db_session, memory)

    # Memory's embedding stays None (nothing was set before the exception).
    assert memory.embedding is None
    assert memory.embedding_model is None


def test_embed_memory_bad_response_propagates(db_session):
    from app.services.errors import OllamaBadResponseError

    memory = _make_memory(db_session)

    with patch(
        "app.services.memory_embedding.generate_embedding",
        side_effect=OllamaBadResponseError("garbage"),
    ):
        with pytest.raises(OllamaBadResponseError):
            embed_memory(db_session, memory)

    assert memory.embedding is None
    assert memory.embedding_model is None


# ===========================================================================
# embed_memories — batch helper
# ===========================================================================

def test_embed_memories_embeds_all(db_session):
    """Batch helper embeds every memory in the list."""
    memories = [
        _make_memory(db_session, content=f"Memory {i}.")
        for i in range(3)
    ]

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        result = embed_memories(db_session, memories)

    assert result is memories    # same list, mutated in place
    assert mock_embed.call_count == 3
    for m in memories:
        assert m.embedding is not None
        assert len(m.embedding) == 768
        assert m.embedding_model == settings.EMBEDDING_MODEL


def test_embed_memories_empty_list(db_session):
    """Empty batch — no work, empty return."""
    with patch(
        "app.services.memory_embedding.generate_embedding",
    ) as mock_embed:
        result = embed_memories(db_session, [])

    assert result == []
    mock_embed.assert_not_called()


def test_embed_memories_custom_model(db_session):
    """Custom model is passed to each embed_memory call."""
    memories = [_make_memory(db_session, content="A."), _make_memory(db_session, content="B.")]

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        embed_memories(db_session, memories, model="custom-model:v1")

    assert mock_embed.call_count == 2
    for call in mock_embed.call_args_list:
        assert call.kwargs["model"] == "custom-model:v1"
    for m in memories:
        assert m.embedding_model == "custom-model:v1"


def test_embed_memories_fails_on_first_error(db_session):
    """If the second embedding fails, the exception propagates and the
    caller can roll back everything (including the first memory's
    embedding, since none were committed)."""
    memories = [
        _make_memory(db_session, content="A."),
        _make_memory(db_session, content="B."),
        _make_memory(db_session, content="C."),
    ]

    call_count = {"n": 0}

    def flaky(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OllamaUnavailableError("down at memory 2")
        return _fake_embedding()

    with patch(
        "app.services.memory_embedding.generate_embedding",
        side_effect=flaky,
    ):
        with pytest.raises(OllamaUnavailableError):
            embed_memories(db_session, memories)

    # First memory was embedded (in the transaction), second raised,
    # third was never attempted.
    assert memories[0].embedding is not None
    assert memories[1].embedding is None
    assert memories[2].embedding is None

    # Rollback clears everything — the memories themselves (created in
    # this transaction) are gone too.
    db_session.rollback()

    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []


def test_embed_memories_does_not_commit(db_session):
    """After successful batch, a rollback undoes all memory creations
    and all embeddings together."""
    memories = [
        _make_memory(db_session, content=f"M{i}.")
        for i in range(3)
    ]

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ):
        embed_memories(db_session, memories)

    # All embedded in-session.
    assert all(m.embedding is not None for m in memories)

    db_session.rollback()

    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []


# ===========================================================================
# backfill_memory_embeddings
# ===========================================================================

def test_backfill_empty_database_returns_zero(db_session):
    """No memories → 0, no LLM calls."""
    with patch(
        "app.services.memory_embedding.generate_embedding",
    ) as mock_embed:
        count = backfill_memory_embeddings(db_session)

    assert count == 0
    mock_embed.assert_not_called()


def test_backfill_no_eligible_memories_returns_zero(db_session):
    """All memories already embedded → 0, no LLM calls."""
    m = _make_memory(db_session)
    m.embedding = _fake_embedding()
    m.embedding_model = settings.EMBEDDING_MODEL
    db_session.flush()

    with patch(
        "app.services.memory_embedding.generate_embedding",
    ) as mock_embed:
        count = backfill_memory_embeddings(db_session)

    assert count == 0
    mock_embed.assert_not_called()


def test_backfill_embeds_all_missing(db_session):
    """Multiple memories without embeddings → all embedded, correct count."""
    memories = [
        _make_memory(db_session, content=f"M{i}.")
        for i in range(3)
    ]

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        count = backfill_memory_embeddings(db_session)

    assert count == 3
    assert mock_embed.call_count == 3

    for m in memories:
        db_session.refresh(m)
        assert m.embedding is not None
        assert m.embedding_model == settings.EMBEDDING_MODEL


def test_backfill_multiple_batches(db_session):
    """More memories than batch_size → processed across multiple batches."""
    memories = [
        _make_memory(db_session, content=f"M{i}.")
        for i in range(7)
    ]

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        count = backfill_memory_embeddings(db_session, batch_size=3)

    # 7 memories, batch_size=3 → 3 batches (3 + 3 + 1).
    assert count == 7
    assert mock_embed.call_count == 7

    for m in memories:
        db_session.refresh(m)
        assert m.embedding is not None


def test_backfill_excludes_inactive_memories(db_session):
    """Inactive (superseded) memories are not backfilled."""
    active = _make_memory(db_session, content="Active.")

    inactive = _make_memory(db_session, content="Inactive.")
    inactive.active = False
    db_session.flush()

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        count = backfill_memory_embeddings(db_session)

    assert count == 1
    assert mock_embed.call_count == 1

    db_session.refresh(active)
    db_session.refresh(inactive)
    assert active.embedding is not None
    assert inactive.embedding is None


def test_backfill_does_not_overwrite_existing_embeddings(db_session):
    """Memories that already have embeddings are skipped."""
    # One already embedded.
    already = _make_memory(db_session, content="Already embedded.")
    original_vec = [0.5] * 768
    already.embedding = original_vec
    already.embedding_model = "old-model"
    db_session.flush()

    # One not embedded.
    needs = _make_memory(db_session, content="Needs embedding.")

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        count = backfill_memory_embeddings(db_session)

    assert count == 1
    assert mock_embed.call_count == 1

    db_session.refresh(already)
    db_session.refresh(needs)

    # Already-embedded memory untouched.
    assert already.embedding == original_vec
    assert already.embedding_model == "old-model"

    # Needs-embedding memory now embedded.
    assert needs.embedding is not None
    assert needs.embedding_model == settings.EMBEDDING_MODEL


def test_backfill_custom_model(db_session):
    """Custom model is stored on backfilled memories."""
    memories = [
        _make_memory(db_session, content=f"M{i}.")
        for i in range(2)
    ]

    with patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=_fake_embedding(),
    ) as mock_embed:
        count = backfill_memory_embeddings(db_session, model="custom-model:v2")

    assert count == 2
    for call in mock_embed.call_args_list:
        assert call.kwargs["model"] == "custom-model:v2"

    for m in memories:
        db_session.refresh(m)
        assert m.embedding_model == "custom-model:v2"


def test_backfill_batch_size_zero_rejected(db_session):
    """batch_size=0 would create an infinite loop — must be rejected."""
    # Note: the current implementation doesn't validate batch_size explicitly.
    # With batch_size=0, .limit(0) returns no rows, so the loop breaks
    # immediately — returning 0. To make this a real error, the implementation
    # should raise. If your implementation validates, this test asserts it.
    #
    # If you want to enforce validation, add to backfill_memory_embeddings:
    #     if batch_size < 1:
    #         raise ValueError("batch_size must be >= 1")
    with pytest.raises(ValueError, match="batch_size"):
        backfill_memory_embeddings(db_session, batch_size=0)


def test_backfill_batch_size_negative_rejected(db_session):
    """batch_size=-1 is invalid (Postgres would reject, but fail earlier)."""
    with pytest.raises(ValueError, match="batch_size"):
        backfill_memory_embeddings(db_session, batch_size=-1)


def test_backfill_embedding_failure_propagates(db_session):
    """Failure mid-batch propagates; caller can roll back everything."""
    memories = [
        _make_memory(db_session, content=f"M{i}.")
        for i in range(3)
    ]

    call_count = {"n": 0}

    def flaky(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OllamaUnavailableError("down at memory 2")
        return _fake_embedding()

    with patch(
        "app.services.memory_embedding.generate_embedding",
        side_effect=flaky,
    ):
        with pytest.raises(OllamaUnavailableError):
            backfill_memory_embeddings(db_session)

    # First memory was embedded in-transaction, second raised,
    # third not attempted.
    db_session.rollback()

    # Rollback undoes everything — memories (created in this transaction)
    # are gone, as are any partial embeddings.
    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []