import hashlib

from sqlalchemy.orm import Session

from app.models import Claim, DocumentChunk
from app.services.claims import ExtractedClaim


MAX_MODEL_NAME_LENGTH = 100


def compute_claim_hash(claim_text: str) -> str:
    """SHA-256 hex digest of the normalized claim text.

    Normalization: strip leading/trailing whitespace only.
    Case and punctuation are preserved (they can carry meaning).

    Raises ValueError if the stripped text is empty — persistence
    assumes validated inputs and refuses to hash a blank string.
    """
    stripped = claim_text.strip()
    if not stripped:
        raise ValueError("claim_text must not be empty or whitespace-only")
    return hashlib.sha256(stripped.encode("utf-8")).hexdigest()


def persist_claims(
    db: Session,
    chunk: DocumentChunk,
    claims: list[ExtractedClaim],
    *,
    extracted_by_model: str,
) -> list[Claim]:
    """Create Claim rows for `claims`, attached to `chunk`.

    Does NOT delete existing claims — the caller (ingestion service)
    owns the extraction lifecycle and decides when claims should be
    replaced. This function only persists the claims you pass in.

    Duplicate inputs (same `claim_hash`) are collapsed; the first
    occurrence wins.

    Does NOT commit. Flushes so that returned Claim rows have their
    `id` populated.

    Assumes `claims` contains validated ExtractedClaim objects —
    `claim_text` is non-empty and confidence is in range. Claims are
    expected to be for `chunk` already; the caller is responsible for
    consistency.

    Raises:
      - ValueError if `chunk.id` is None (chunk must be flushed first).
      - ValueError if `extracted_by_model` exceeds MAX_MODEL_NAME_LENGTH.
      - ValueError if any `claim_text` is empty or whitespace-only.
    """
    if chunk.id is None:
        raise ValueError(
            "chunk must be flushed (have an id) before persisting claims"
        )
    if len(extracted_by_model) > MAX_MODEL_NAME_LENGTH:
        raise ValueError(
            f"extracted_by_model exceeds {MAX_MODEL_NAME_LENGTH} characters "
            f"({len(extracted_by_model)})"
        )

    seen_hashes: set[str] = set()
    new_claims: list[Claim] = []
    for ec in claims:
        h = compute_claim_hash(ec.claim_text)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        new_claims.append(
            Claim(
                chunk_id=chunk.id,
                claim_text=ec.claim_text,
                claim_hash=h,
                confidence=ec.confidence,
                extracted_by_model=extracted_by_model,
            )
        )

    db.add_all(new_claims)
    db.flush()

    return new_claims