import pytest
from unittest.mock import patch

from sqlalchemy import select

from app.models import Claim, Document, DocumentChunk
from app.models.memory import Memory, MemoryType
from app.services.claims import ExtractedClaim
from app.services.document_processing import (
    ClaimStats,
    ContradictionStats,
    DocumentProcessingResult,
    MemoryStats,
    process_document,
)
from app.services.errors import OllamaUnavailableError
from app.services.memory_consolidation_service import MemoryConsolidationResult
from app.services.memory_extraction import _LLMMemoryCandidate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_document_with_chunks(
    db_session,
    *,
    n_chunks: int = 2,
) -> Document:
    doc = Document(title="Doc", content="doc content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    for i in range(n_chunks):
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=i,
            content=f"chunk {i}",
            embedding=[0.1] * 768,
        )
        db_session.add(chunk)
    db_session.commit()

    return doc


def _fake_consolidation_result(
    memory: Memory,
    *,
    duplicate: bool = False,
    superseded_ids: list[int] | None = None,
    contradiction_count: int = 0,
) -> MemoryConsolidationResult:
    return MemoryConsolidationResult(
        memory=memory,
        duplicate=duplicate,
        superseded_memory_ids=superseded_ids or [],
        has_contradictions=contradiction_count > 0,
        contradiction_count=contradiction_count,
    )


# ===========================================================================
# Happy paths
# ===========================================================================

def test_process_document_no_memories_created(db_session):
    doc = _make_document_with_chunks(db_session, n_chunks=2)

    with patch(
        "app.services.document_processing.ingest_document_claims",
        return_value=(2, 4),
    ), patch(
        "app.services.document_processing.retrieve_claims",
        return_value=[],
    ), patch(
        "app.services.document_processing.extract_memories_for_claims",
        return_value=[],
    ), patch(
        "app.services.document_processing.consolidate_memory",
    ) as mock_consolidate:
        result = process_document(db_session, doc)

    assert result.claims.chunks_processed == 2
    assert result.claims.claims_extracted == 4
    assert result.memories.candidates_extracted == 0
    assert result.memories.created == 0
    assert result.memories.duplicates == 0
    assert result.memories.superseded == 0
    assert result.contradictions.detected is False
    assert result.contradictions.count == 0
    mock_consolidate.assert_not_called()


def test_process_document_with_duplicates_superseded_and_contradictions(db_session):
    doc = _make_document_with_chunks(db_session, n_chunks=2)

    m_dup = Memory(content="Dup.", memory_type=MemoryType.FACT, active=True)
    m_contra = Memory(content="Contra.", memory_type=MemoryType.FACT, active=True)
    m_update = Memory(content="Update.", memory_type=MemoryType.FACT, active=True)

    with patch(
        "app.services.document_processing.ingest_document_claims",
        return_value=(2, 4),
    ), patch(
        "app.services.document_processing.retrieve_claims",
        return_value=[],
    ), patch(
        "app.services.document_processing.extract_memories_for_claims",
        return_value=[m_dup, m_contra, m_update],
    ), patch(
        "app.services.document_processing.consolidate_memory",
        side_effect=[
            _fake_consolidation_result(m_dup, duplicate=True),
            _fake_consolidation_result(m_contra, contradiction_count=2),
            _fake_consolidation_result(m_update, superseded_ids=[100, 101]),
        ],
    ):
        result = process_document(db_session, doc)

    assert result.claims.claims_extracted == 4
    assert result.memories.candidates_extracted == 3
    assert result.memories.created == 3
    assert result.memories.duplicates == 1
    assert result.memories.superseded == 2
    assert result.contradictions.detected is True
    assert result.contradictions.count == 2


# ===========================================================================
# Failure propagation
# ===========================================================================

def test_stage_1_failure_propagates(db_session):
    doc = _make_document_with_chunks(db_session)

    with patch(
        "app.services.document_processing.ingest_document_claims",
        side_effect=OllamaUnavailableError("stage 1 down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            process_document(db_session, doc)


def test_stage_2_failure_propagates(db_session):
    doc = _make_document_with_chunks(db_session)

    with patch(
        "app.services.document_processing.ingest_document_claims",
        return_value=(2, 4),
    ), patch(
        "app.services.document_processing.retrieve_claims",
        return_value=[],
    ), patch(
        "app.services.document_processing.extract_memories_for_claims",
        side_effect=OllamaUnavailableError("stage 2 down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            process_document(db_session, doc)


def test_stage_3_failure_propagates(db_session):
    doc = _make_document_with_chunks(db_session)
    memory = Memory(content="M.", memory_type=MemoryType.FACT, active=True)

    with patch(
        "app.services.document_processing.ingest_document_claims",
        return_value=(2, 4),
    ), patch(
        "app.services.document_processing.retrieve_claims",
        return_value=[],
    ), patch(
        "app.services.document_processing.extract_memories_for_claims",
        return_value=[memory],
    ), patch(
        "app.services.document_processing.consolidate_memory",
        side_effect=OllamaUnavailableError("stage 3 down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            process_document(db_session, doc)


# ===========================================================================
# No commit (shape check with mocked services)
# ===========================================================================

def test_process_document_does_not_commit(db_session):
    """The document was committed by the test helper before
    process_document was called. process_document does not commit — any
    writes it made would be rolled back by the caller. Here services are
    mocked, so no real writes occur; this test verifies that rollback
    does not affect the pre-existing committed document.

    A stronger integration test (with real writes, LLM mocked) is
    test_stage_3_failure_rollback_with_real_writes.
    """
    doc = _make_document_with_chunks(db_session, n_chunks=1)
    doc_id = doc.id
    memory = Memory(content="M.", memory_type=MemoryType.FACT, active=True)

    with patch(
        "app.services.document_processing.ingest_document_claims",
        return_value=(1, 2),
    ), patch(
        "app.services.document_processing.retrieve_claims",
        return_value=[],
    ), patch(
        "app.services.document_processing.extract_memories_for_claims",
        return_value=[memory],
    ), patch(
        "app.services.document_processing.consolidate_memory",
        return_value=_fake_consolidation_result(memory),
    ):
        process_document(db_session, doc)

    db_session.rollback()

    # The committed document survives.
    assert db_session.get(Document, doc_id) is not None
    # No claims or memories were persisted (mocks prevented writes).
    assert list(db_session.scalars(select(Claim)).all()) == []
    assert list(db_session.scalars(select(Memory)).all()) == []


# ===========================================================================
# Real-writes integration test for rollback (stage 3 failure)
# ===========================================================================

def test_stage_3_failure_rollback_with_real_writes(db_session):
    """A failure during consolidation leaves no claims or memories after
    the caller rolls back. Real services run; LLM calls are mocked at
    the service boundary (including memory candidate extraction so a
    memory is created and the consolidation loop executes)."""

    doc = _make_document_with_chunks(db_session, n_chunks=1)
    doc_id = doc.id

    def fake_extract_claims(text, document_id, chunk_index, *, model=None):
        return [
            ExtractedClaim(
                claim_text="A test fact.",
                document_id=document_id,
                chunk_index=chunk_index,
                confidence=0.9,
            )
        ]

    def fake_generate_embedding(text, *, model=None):
        return [0.1] * 768

    # A candidate so extract_memories_for_claims creates at least one
    # memory — otherwise the consolidation loop never runs and the
    # consolidate_memory mock never fires.
    fake_candidate = _LLMMemoryCandidate(
        claim_index=0,
        memory_type=MemoryType.FACT,
        content="A test memory.",
        confidence=0.9,
    )

    with patch(
        "app.services.claim_extraction.extract_claims",
        side_effect=fake_extract_claims,
    ), patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=fake_extract_claims,
    ), patch(
        "app.services.embedding.generate_embedding",
        side_effect=fake_generate_embedding,
    ), patch(
        "app.services.memory_embedding.generate_embedding",
        side_effect=fake_generate_embedding,
    ), patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[fake_candidate],
    ), patch(
        "app.services.document_processing.consolidate_memory",
        side_effect=RuntimeError("stage 3 fail"),
    ):
        with pytest.raises(RuntimeError, match="stage 3 fail"):
            process_document(db_session, doc)

    db_session.rollback()

    # No claims, no memories from the failed pipeline.
    assert list(db_session.scalars(select(Claim)).all()) == []
    assert list(db_session.scalars(select(Memory)).all()) == []

    # The committed document and its chunks survive.
    assert db_session.get(Document, doc_id) is not None
    surviving_chunks = list(db_session.scalars(
        select(DocumentChunk).where(DocumentChunk.document_id == doc_id)
    ).all())
    assert len(surviving_chunks) == 1