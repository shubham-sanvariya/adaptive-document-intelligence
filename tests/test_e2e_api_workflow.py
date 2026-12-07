"""
End-to-end API workflow test.

Runs the complete memory pipeline against real Postgres and real Ollama:
  - POST /documents
  - POST /documents/{id}/memories/extract
  - Read the DB directly to verify claims, memories, embeddings.

Marked as @pytest.mark.integration; excluded from the default suite via
`addopts = "-m 'not integration'"`. Run with:
    uv run pytest -m integration -v

Requires:
  - A running Ollama instance (default: http://localhost:11434).
  - A running Postgres test database with the pgvector extension.
  - The test_documents / memories schema migrated.
"""

import pytest
from sqlalchemy import select

from app.models import Claim, Document, DocumentChunk
from app.models.memory import Memory


pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_claims_for_document(db_session, document_id: int) -> list[Claim]:
    """Retrieve all claims for a document via the chunk join."""
    return list(
        db_session.scalars(
            select(Claim)
            .join(DocumentChunk, Claim.chunk_id == DocumentChunk.id)
            .where(DocumentChunk.document_id == document_id)
            .order_by(Claim.id)
        ).all()
    )


def _get_memories_for_document(db_session, document_id: int) -> list[Memory]:
    """Retrieve all memories sourced from a document."""
    return list(
        db_session.scalars(
            select(Memory)
            .where(Memory.source_document_id == document_id)
            .order_by(Memory.id)
        ).all()
    )


def _get_chunks_for_document(db_session, document_id: int) -> list[DocumentChunk]:
    return list(
        db_session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
    )


# ---------------------------------------------------------------------------
# Full workflow test
# ---------------------------------------------------------------------------

def test_full_workflow_document_to_memories(client, db_session):
    """End-to-end: upload a document, process it, verify claims/memories/embeddings
    exist in the database, and confirm the HTTP response counts match DB state.
    """
    # ---- Step 1: upload a document ----
    # Long enough to produce 2+ chunks (chunk_size=1000 default).
    document_content = (
        "The project uses PostgreSQL version 16 as its primary database. "
        "All user information is stored in this database, including "
        "account records and preferences. "
        "Employees are entitled to 20 days of paid annual leave per year. "
        "Leave requests must be submitted through the HR portal at least "
        "two weeks in advance. "
        "The application is deployed on Kubernetes in a three-node cluster. "
        "For testing purposes, a single-node kind cluster is used."
    )

    create_response = client.post(
        "/documents",
        json={
            "title": "End-to-end test document",
            "content": document_content,
            "source": "e2e-test",
        },
    )
    assert create_response.status_code == 201, (
        f"Document creation failed: {create_response.status_code} "
        f"{create_response.text}"
    )
    doc_data = create_response.json()
    document_id = doc_data["id"]

    # ---- Step 2: verify chunks and embeddings were created ----
    chunks = _get_chunks_for_document(db_session, document_id)
    assert len(chunks) >= 1, "Expected at least one chunk"
    for chunk in chunks:
        assert chunk.content, "Chunk content should not be empty"
        assert chunk.embedding is not None, (
            f"Chunk {chunk.chunk_index} has no embedding"
        )
        assert len(chunk.embedding) == 768, (
            f"Chunk {chunk.chunk_index} embedding has wrong dimension: "
            f"{len(chunk.embedding)}"
        )

    # ---- Step 3: trigger memory extraction ----
    process_response = client.post(
        f"/documents/{document_id}/memories/extract"
    )
    assert process_response.status_code == 200, (
        f"Memory extraction failed: {process_response.status_code} "
        f"{process_response.text}"
    )
    body = process_response.json()

    # ---- Step 4: verify response structure ----
    assert body["document_id"] == document_id
    assert body["status"] == "completed"
    assert body["claims"]["chunks_processed"] == len(chunks)
    assert body["claims"]["claims_extracted"] >= 0
    assert body["memories"]["candidates_extracted"] >= 0
    assert body["memories"]["created"] >= 0
    assert body["memories"]["duplicates"] >= 0
    assert body["memories"]["superseded"] >= 0
    assert "detected" in body["contradictions"]
    assert "count" in body["contradictions"]

    # ---- Step 5: verify claims were persisted ----
    claims = _get_claims_for_document(db_session, document_id)
    assert len(claims) == body["claims"]["claims_extracted"], (
        f"Claim count mismatch: HTTP says {body['claims']['claims_extracted']}, "
        f"DB has {len(claims)}"
    )
    for claim in claims:
        assert claim.claim_text, "Claim text should not be empty"
        assert claim.extracted_by_model, "Claim should record its source model"
        assert claim.claim_hash, "Claim should have a hash"

    # ---- Step 6: verify memories were persisted with embeddings ----
    memories = _get_memories_for_document(db_session, document_id)
    assert len(memories) == body["memories"]["created"], (
        f"Memory count mismatch: HTTP says {body['memories']['created']}, "
        f"DB has {len(memories)}"
    )
    for memory in memories:
        assert memory.content, "Memory content should not be empty"
        assert memory.embedding is not None, (
            f"Memory {memory.id} has no embedding"
        )
        assert len(memory.embedding) == 768, (
            f"Memory {memory.id} embedding has wrong dimension: "
            f"{len(memory.embedding)}"
        )
        assert memory.embedding_model, (
            f"Memory {memory.id} has no embedding_model"
        )
        # Every memory created by this pipeline starts active unless
        # consolidation deactivated it as a duplicate.
        # (post-consolidation state is verified below by counts)

    # ---- Step 7: verify consolidation accounting ----
    # The HTTP response's duplicate count should match the number of
    # memories that consolidation deactivated.
    actual_duplicates = sum(1 for m in memories if not m.active)
    assert actual_duplicates == body["memories"]["duplicates"], (
        f"Duplicate count mismatch: HTTP says "
        f"{body['memories']['duplicates']}, DB has {actual_duplicates} "
        f"deactivated memories"
    )

    # ---- Step 8: verify supersession consistency ----
    # Every superseded memory (superseded_by set) should be inactive.
    # (This cross-checks the consolidation actions against the DB.)
    superseded_records = list(
        db_session.scalars(
            select(Memory)
            .where(Memory.superseded_by.is_not(None))
        ).all()
    )
    for m in superseded_records:
        assert m.active is False, (
            f"Memory {m.id} has superseded_by set but is still active"
        )

    # ---- Step 9: no orphaned embeddings ----
    # Every memory with an embedding must also have an embedding_model.
    for memory in memories:
        if memory.embedding is not None:
            assert memory.embedding_model is not None, (
                f"Memory {memory.id} has embedding but no embedding_model"
            )


# ---------------------------------------------------------------------------
# Repeat-processing behavior (documented current state)
# ---------------------------------------------------------------------------

def test_repeat_processing_current_behavior(client, db_session):
    """Document the current repeat-processing behavior.

    Re-running /documents/{id}/memories/extract does NOT skip unchanged
    work. Claims are idempotent per chunk (via the extraction hash), but
    memory extraction re-runs: new candidate memories are created, and
    consolidation attempts to deactivate duplicates.

    This test does not assert a specific outcome for memory counts — the
    LLM's classification behavior determines whether new memories are
    duplicates or genuinely distinct. Instead, it verifies:
      - Claims are NOT duplicated (idempotent).
      - The endpoint succeeds both times.
      - The final memory count is >= the first run's count (memories
        accumulate until consolidation deactivates duplicates).
    """
    document_content = (
        "The project uses PostgreSQL version 16 as its primary database. "
        "Employees are entitled to 20 days of paid annual leave per year."
    )

    create_response = client.post(
        "/documents",
        json={
            "title": "Repeat-processing test",
            "content": document_content,
            "source": "e2e-repeat",
        },
    )
    assert create_response.status_code == 201
    document_id = create_response.json()["id"]

    # First processing.
    first = client.post(f"/documents/{document_id}/memories/extract")
    assert first.status_code == 200
    first_body = first.json()

    claims_after_first = _get_claims_for_document(db_session, document_id)
    memories_after_first = _get_memories_for_document(db_session, document_id)

    # Second processing.
    second = client.post(f"/documents/{document_id}/memories/extract")
    assert second.status_code == 200
    second_body = second.json()

    claims_after_second = _get_claims_for_document(db_session, document_id)
    memories_after_second = _get_memories_for_document(db_session, document_id)

    # Claims are idempotent: the extraction hash prevents re-extraction.
    assert len(claims_after_second) == len(claims_after_first), (
        f"Claims should be idempotent: first run {len(claims_after_first)}, "
        f"second run {len(claims_after_second)}"
    )

    # Memory count: the second run creates new candidates (current
    # behavior). Consolidation may deactivate some as duplicates, so
    # the total may grow or stay the same, but not shrink.
    assert len(memories_after_second) >= len(memories_after_first), (
        f"Memory count should not decrease: first run "
        f"{len(memories_after_first)}, second run "
        f"{len(memories_after_second)}"
    )

    # If you want to tighten this test later, replace the >= with a
    # stricter assertion once idempotency (via a processing fingerprint)
    # is implemented:
    #   assert len(memories_after_second) == len(memories_after_first)
    # and:
    #   assert second_body["memories"]["created"] == 0