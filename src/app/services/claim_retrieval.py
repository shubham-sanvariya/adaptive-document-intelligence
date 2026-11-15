from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Claim, DocumentChunk
from app.services.claims import ExtractedClaim


def retrieve_claims(
    db: Session,
    *,
    document_id: int | None = None,
) -> list[ExtractedClaim]:
    """Retrieve persisted claims as domain ``ExtractedClaim`` objects.

    Without ``document_id``, retrieves claims across all documents.
    With ``document_id``, restricts to claims belonging to that document.

    Source identifiers (``document_id``, ``chunk_index``) come from the
    associated ``DocumentChunk``. ``confidence`` is preserved verbatim,
    including ``None`` for claims persisted without one.

    Results are returned in deterministic order:
    ``(document_id ASC, chunk_index ASC, Claim.id ASC)``.

    Orphaned claims cannot exist — ``Claim.chunk_id`` has
    ``ON DELETE CASCADE`` — so the join is exact.

    Does not call any LLM or perform analysis; pure data retrieval.
    """
    stmt = (
        select(
            Claim.claim_text,
            Claim.confidence,
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
        )
        .join(DocumentChunk, Claim.chunk_id == DocumentChunk.id)
        .order_by(
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            Claim.id,
        )
    )

    if document_id is not None:
        stmt = stmt.where(DocumentChunk.document_id == document_id)

    rows = db.execute(stmt).all()

    return [
        ExtractedClaim(
            claim_text=row.claim_text,
            document_id=row.document_id,
            chunk_index=row.chunk_index,
            confidence=row.confidence,
        )
        for row in rows
    ]