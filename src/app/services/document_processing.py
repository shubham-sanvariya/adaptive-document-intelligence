import logging

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models import Document
from app.services.claim_ingestion import EXTRACTION_PROMPT_VERSION
from app.services.claim_retrieval import retrieve_claims
from app.services.document_claim_ingestion import ingest_document_claims
from app.services.memory_consolidation_service import consolidate_memory
from app.services.memory_extraction import extract_memories_for_claims

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result schemas
# ---------------------------------------------------------------------------

class ClaimStats(BaseModel):
    chunks_processed: int
    claims_extracted: int


class MemoryStats(BaseModel):
    candidates_extracted: int
    created: int
    duplicates: int
    superseded: int


class ContradictionStats(BaseModel):
    detected: bool
    count: int


class DocumentProcessingResult(BaseModel):
    claims: ClaimStats
    memories: MemoryStats
    contradictions: ContradictionStats


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def process_document(
    db: Session,
    document: Document,
    *,
    model: str | None = None,
    embedding_model: str | None = None,
    user_id: int | None = None,
) -> DocumentProcessingResult:
    """Run the full claim + memory pipeline on a document.

    Three stages, all within the caller's transaction:

      1. Claim extraction + persistence (per chunk).
      2. Memory extraction + creation + embedding (from the document's
         claims).
      3. Consolidation for each newly created memory.

    Does NOT commit. The caller (the endpoint) owns the transaction.
    Any exception propagates unchanged — the caller rolls back, undoing
    all stages together.

    Model resolution: ``resolved_model`` (= ``model`` or
    ``settings.GENERATION_MODEL``) is used consistently across all three
    stages. ``embedding_model`` is passed through as-is and may be
    ``None`` — the embedding services apply their own default
    (``settings.EMBEDDING_MODEL``).

    Idempotency (deferred to a future milestone): repeated processing
    of the same document currently re-runs all stages. Claim extraction
    is idempotent per chunk (via the extraction hash), but memory
    extraction creates new candidate memories and relies on
    consolidation to deactivate duplicates. This can produce additional
    memory records on re-runs until stronger idempotency is added (e.g.,
    a processing fingerprint).

    Metrics coupling (revisit if candidate filtering is added):
    ``candidates_extracted`` and ``created`` are currently the same
    value — ``extract_memories_for_claims`` creates exactly one persisted
    memory per extracted candidate. If candidate filtering or rejection
    is introduced, these will need to diverge.

    Raises:
      - All exceptions from the underlying services
        (OllamaUnavailableError, OllamaBadResponseError, ValueError).
    """
    resolved_model = model or settings.GENERATION_MODEL

    # ---- Stage 1: claim extraction ----
    chunks_processed, claims_extracted = ingest_document_claims(
        db,
        document,
        model=resolved_model,
        prompt_version=EXTRACTION_PROMPT_VERSION,
    )

    # ---- Stage 2: memory extraction + embedding ----
    document_claims = retrieve_claims(db, document_id=document.id)

    memories = extract_memories_for_claims(
        db,
        document_claims,
        model=resolved_model,
        embedding_model=embedding_model,
        user_id=user_id,
    )

    # See docstring: candidates_extracted and created are currently
    # equal by construction. Kept as separate fields for future
    # divergence if candidate filtering is added.
    candidates_extracted = len(memories)
    created = len(memories)

    # ---- Stage 3: consolidation ----
    duplicate_count = 0
    superseded_count = 0
    contradiction_count = 0

    for memory in memories:
        result = consolidate_memory(db, memory, model=resolved_model)
        if result.duplicate:
            duplicate_count += 1
        superseded_count += len(result.superseded_memory_ids)
        contradiction_count += result.contradiction_count

    return DocumentProcessingResult(
        claims=ClaimStats(
            chunks_processed=chunks_processed,
            claims_extracted=claims_extracted,
        ),
        memories=MemoryStats(
            candidates_extracted=candidates_extracted,
            created=created,
            duplicates=duplicate_count,
            superseded=superseded_count,
        ),
        contradictions=ContradictionStats(
            detected=contradiction_count > 0,
            count=contradiction_count,
        ),
    )   