from sqlalchemy.orm import Session

from app.services.claim_retrieval import retrieve_claims
from app.services.claims import ExtractedClaim
from app.services.contradiction_detection import detect_contradictions
from app.services.contradictions import Contradiction


def _same_claim(a: ExtractedClaim, b: ExtractedClaim) -> bool:
    """Two claims are identical if they share source and text."""
    return (
        a.document_id == b.document_id
        and a.chunk_index == b.chunk_index
        and a.claim_text == b.claim_text
    )


def _is_eligible(
    a: ExtractedClaim,
    b: ExtractedClaim,
    *,
    include_same_document: bool,
) -> bool:
    """Pair policy. Returns True iff (a, b) should be compared.

    Rules:
      - Same claim (identical source + text): never eligible.
      - Different documents: always eligible.
      - Same document, different chunks: eligible only with
        ``include_same_document=True``.
      - Same document, same chunk: never eligible.
    """
    if _same_claim(a, b):
        return False
    if a.document_id == b.document_id:
        if not include_same_document:
            return False
        if a.chunk_index == b.chunk_index:
            return False
    return True


def _select_pairs(
    claims: list[ExtractedClaim],
    *,
    include_same_document: bool,
) -> list[tuple[ExtractedClaim, ExtractedClaim]]:
    """Generate eligible pairs in canonical (i < j) order.

    Deterministic given a deterministic input list. Same iteration
    order as ``itertools.combinations``.
    """
    pairs: list[tuple[ExtractedClaim, ExtractedClaim]] = []
    n = len(claims)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = claims[i], claims[j]
            if _is_eligible(a, b, include_same_document=include_same_document):
                pairs.append((a, b))
    return pairs


def find_contradictions(
    db: Session,
    *,
    document_id: int | None = None,
    include_same_document: bool = False,
    max_pairs: int = 50,
    min_confidence: float = 0.7,
) -> list[Contradiction]:
    """Detect contradictions across retrieved claims under a pair policy.

    Pair policy:
      - Different documents: always eligible.
      - Same document, different chunks: eligible only with
        ``include_same_document=True``.
      - Same chunk: never eligible.
      - Identical claim text + same source: never eligible
        (self-comparison).

    ``max_pairs`` caps the number of ELIGIBLE pairs sent to the
    detector. If the eligible count exceeds it, ``ValueError`` is
    raised before any Ollama call.

    When no eligible pairs exist, returns ``[]`` without calling
    Ollama. The detector receives the explicit pair list via its
    ``pairs=`` parameter, so it doesn't generate (or spend LLM budget
    on) pairs the policy excludes.
    """
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must be between 0.0 and 1.0")

    claims = retrieve_claims(db, document_id=document_id)

    if len(claims) < 2:
        return []

    eligible_pairs = _select_pairs(
        claims, include_same_document=include_same_document
    )

    if len(eligible_pairs) > max_pairs:
        raise ValueError(
            f"{len(eligible_pairs)} eligible pairs (from {len(claims)} claims) "
            f"exceeds max_pairs={max_pairs}. "
            f"Narrow the scope by passing a specific document_id, "
            f"or increase max_pairs."
        )

    if not eligible_pairs:
        return []

    return detect_contradictions(
        claims,
        pairs=eligible_pairs,
        max_pairs=max_pairs,
        min_confidence=min_confidence,
    )