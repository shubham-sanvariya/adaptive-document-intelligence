import pytest
from pydantic import ValidationError

from app.services.claims import ExtractedClaim
from app.services.contradictions import Contradiction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _claim(
    text: str = "Some fact.",
    document_id: int = 1,
    chunk_index: int = 0,
    confidence: float | None = 0.9,
) -> ExtractedClaim:
    return ExtractedClaim(
        claim_text=text,
        document_id=document_id,
        chunk_index=chunk_index,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------

def test_valid_contradiction_accepted():
    a = _claim("Employees receive 20 days of leave.", document_id=1, chunk_index=0)
    b = _claim("Employees receive 25 days of leave.", document_id=2, chunk_index=1)

    c = Contradiction(
        claim_a=a,
        claim_b=b,
        explanation="The number of leave days differs between the two policies.",
        confidence=0.85,
    )

    assert c.claim_a is a
    assert c.claim_b is b
    assert c.explanation.startswith("The number of leave days")
    assert c.confidence == 0.85


def test_same_document_different_chunks_allowed():
    # Same document, different chunk indices → not self-contradiction.
    a = _claim("The policy allows 20 days.", document_id=1, chunk_index=0)
    b = _claim("The policy allows 25 days.", document_id=1, chunk_index=1)

    c = Contradiction(
        claim_a=a,
        claim_b=b,
        explanation="Same document, different chunk gives a different number.",
        confidence=0.6,
    )

    assert c.claim_a.document_id == c.claim_b.document_id == 1
    assert c.claim_a.chunk_index != c.claim_b.chunk_index


def test_same_source_different_claim_text_allowed():
    # Same document AND chunk, but different claim text.
    # This is not self-contradiction — it's two distinct claims in one chunk.
    a = _claim("Employees get 20 days.", document_id=1, chunk_index=0)
    b = _claim("Unused days may be carried forward.", document_id=1, chunk_index=0)

    c = Contradiction(
        claim_a=a,
        claim_b=b,
        explanation="These statements come from the same chunk but conflict.",
        confidence=0.5,
    )

    assert c.claim_a.document_id == c.claim_b.document_id
    assert c.claim_a.chunk_index == c.claim_b.chunk_index
    assert c.claim_a.claim_text != c.claim_b.claim_text


def test_confidence_boundaries_accepted():
    a = _claim(document_id=1)
    b = _claim(document_id=2)

    # Both boundaries must be valid.
    Contradiction(claim_a=a, claim_b=b, explanation="zero", confidence=0.0)
    Contradiction(claim_a=a, claim_b=b, explanation="one", confidence=1.0)


def test_explanation_is_stripped():
    a = _claim(document_id=1)
    b = _claim(document_id=2)

    c = Contradiction(
        claim_a=a,
        claim_b=b,
        explanation="  extra whitespace  ",
        confidence=0.5,
    )

    assert c.explanation == "extra whitespace"


# ---------------------------------------------------------------------------
# Self-contradiction rejection
# ---------------------------------------------------------------------------

def test_identical_claims_from_same_source_rejected():
    a = _claim("Same text.", document_id=3, chunk_index=2)
    b = _claim("Same text.", document_id=3, chunk_index=2)

    with pytest.raises(ValidationError, match="cannot contradict itself"):
        Contradiction(
            claim_a=a,
            claim_b=b,
            explanation="a claim cannot conflict with itself",
            confidence=0.9,
        )


# ---------------------------------------------------------------------------
# Confidence validation
# ---------------------------------------------------------------------------

def test_confidence_below_zero_rejected():
    a = _claim(document_id=1)
    b = _claim(document_id=2)

    with pytest.raises(ValidationError):
        Contradiction(claim_a=a, claim_b=b, explanation="x", confidence=-0.01)


def test_confidence_above_one_rejected():
    a = _claim(document_id=1)
    b = _claim(document_id=2)

    with pytest.raises(ValidationError):
        Contradiction(claim_a=a, claim_b=b, explanation="x", confidence=1.01)


# ---------------------------------------------------------------------------
# Explanation validation
# ---------------------------------------------------------------------------

def test_empty_explanation_rejected():
    a = _claim(document_id=1)
    b = _claim(document_id=2)

    with pytest.raises(ValidationError):
        Contradiction(claim_a=a, claim_b=b, explanation="", confidence=0.5)


def test_whitespace_only_explanation_rejected():
    a = _claim(document_id=1)
    b = _claim(document_id=2)

    with pytest.raises(ValidationError):
        Contradiction(claim_a=a, claim_b=b, explanation="   \n\t ", confidence=0.5)


# ---------------------------------------------------------------------------
# Nested validation
# ---------------------------------------------------------------------------

def test_invalid_claim_inside_contradiction_rejected():
    # Invalid because claim_text is empty → ExtractedClaim rejects it.
    # The exception happens before we even construct the Contradiction.
    with pytest.raises(ValidationError):
        ExtractedClaim(claim_text="", document_id=1, chunk_index=0)