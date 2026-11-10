from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk
from app.services.claim_ingestion import ingest_chunk_claims


def ingest_document_claims(
    db: Session,
    document: Document,
    *,
    model: str,
    prompt_version: str,
) -> tuple[int, int]:
    """Extract and persist claims for every chunk of `document`.

    Chunks are processed in ``chunk_index`` order. Each chunk goes
    through ``ingest_chunk_claims``, which handles idempotency: chunks
    with matching extraction hashes skip Ollama and return their
    existing claims.

    Does NOT commit — the caller owns the transaction. Flushes are
    handled by ``ingest_chunk_claims`` per chunk.

    Returns:
      - ``chunks_processed``: number of chunks examined (every chunk
        of the document, whether or not extraction actually ran).
      - ``claims_extracted``: total number of claims available for
        the document after processing — sum of returned claims across
        chunks, including claims served from the idempotent cache.
    """
    chunks = list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
    )

    total_claims = 0
    for chunk in chunks:
        claims = ingest_chunk_claims(
            db,
            chunk,
            model=model,
            prompt_version=prompt_version,
        )
        total_claims += len(claims)

    return len(chunks), total_claims