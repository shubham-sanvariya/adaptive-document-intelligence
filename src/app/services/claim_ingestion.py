from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import Claim, DocumentChunk
from app.services.claim_extraction import extract_claims
from app.services.claim_persistence import persist_claims


# Bump when the extraction prompt changes in a way that could alter
# output. Makes existing claims stale on the next ingestion pass.
EXTRACTION_PROMPT_VERSION = "v1"


def compute_extraction_hash(
    chunk: DocumentChunk,
    *,
    model: str,
    prompt_version: str,
) -> str:
    """Deterministic SHA-256 hex digest of the extraction configuration.

    Combines content, model, and prompt_version via canonical JSON
    serialization. Excludes chunk_id, document_id, chunk_index, and
    timestamps — none of these affect the extraction output, so
    including them would break idempotency.
    """
    import hashlib
    import json

    payload = json.dumps(
        {
            "content": chunk.content,
            "model": model,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ingest_chunk_claims(
    db: Session,
    chunk: DocumentChunk,
    *,
    model: str,
    prompt_version: str,
) -> list[Claim]:
    """Extract and persist claims for `chunk`, idempotently.

    On a hash match, existing claims are returned without calling
    Ollama. Otherwise: extract (via ``extract_claims`` with the
    caller-supplied ``model``), delete stale claims, persist new
    ones, update the hash, flush. Never commits.

    The ``model`` argument is passed to both the extraction call
    and the persistence layer, so the stored ``extracted_by_model``
    is guaranteed to reflect what actually ran.
    """
    if chunk.id is None:
        raise ValueError(
            "chunk must be flushed (have an id) before ingesting claims"
        )

    expected_hash = compute_extraction_hash(
        chunk, model=model, prompt_version=prompt_version
    )

    # Idempotent path — return existing claims without extraction.
    if chunk.extracted_claims_hash == expected_hash:
        return list(
            db.scalars(
            select(Claim)
            .where(Claim.chunk_id == chunk.id)
            .order_by(Claim.id)
        ).all()
        )

    # Extract first: if this fails, nothing below runs, old claims
    # and hash are untouched.
    extracted = extract_claims(
        text=chunk.content,
        document_id=chunk.document_id,
        chunk_index=chunk.chunk_index,
        model=model,   # <-- forwarded explicitly
    )

    # Replace claims atomically within the caller's transaction.
    db.execute(delete(Claim).where(Claim.chunk_id == chunk.id))

    claims = persist_claims(
        db,
        chunk,
        extracted,
        extracted_by_model=model,
    )

    # Only mark current after successful persistence.
    chunk.extracted_claims_hash = expected_hash
    db.flush()

    return claims