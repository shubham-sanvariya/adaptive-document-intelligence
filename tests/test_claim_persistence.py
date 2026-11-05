import pytest

from app.models import Claim, Document, DocumentChunk
from app.services.claim_persistence import compute_claim_hash, persist_claims
from app.services.claims import ExtractedClaim


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _claim(
    text: str = "Some fact.",
    confidence: float | None = 0.9,
) -> ExtractedClaim:
    return ExtractedClaim(
        claim_text=text,
        document_id=1,
        chunk_index=0,
        confidence=confidence,
    )


def _make_chunk(db_session) -> DocumentChunk:
    doc = Document(title="Doc", content="content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        content="chunk content",
        embedding=None,
    )
    db_session.add(chunk)
    db_session.commit()
    db_session.refresh(chunk)
    return chunk


# ---------------------------------------------------------------------------
# compute_claim_hash
# ---------------------------------------------------------------------------

def test_claim_hash_is_deterministic():
    assert compute_claim_hash("A") == compute_claim_hash("A")


def test_claim_hash_strips_whitespace():
    assert compute_claim_hash("  A  ") == compute_claim_hash("A")


def test_claim_hash_preserves_case():
    assert compute_claim_hash("A") != compute_claim_hash("a")


def test_claim_hash_preserves_punctuation():
    assert compute_claim_hash("Is it?") != compute_claim_hash("Is it.")


def test_claim_hash_is_64_hex_chars():
    h = compute_claim_hash("anything")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_claim_hash_rejects_empty_string():
    with pytest.raises(ValueError, match="empty"):
        compute_claim_hash("")


def test_claim_hash_rejects_whitespace_only():
    with pytest.raises(ValueError, match="empty"):
        compute_claim_hash("   \n\t ")


# ---------------------------------------------------------------------------
# persist_claims — happy path
# ---------------------------------------------------------------------------

def test_persist_single_claim(db_session):
    chunk = _make_chunk(db_session)
    ec = _claim("Employees get 20 days.", confidence=0.9)

    claims = persist_claims(
        db_session,
        chunk,
        [ec],
        extracted_by_model="gemma4:latest-64k",
    )

    assert len(claims) == 1
    c = claims[0]
    assert c.id is not None
    assert c.chunk_id == chunk.id
    assert c.claim_text == "Employees get 20 days."
    assert c.claim_hash == compute_claim_hash("Employees get 20 days.")
    assert c.confidence == 0.9
    assert c.extracted_by_model == "gemma4:latest-64k"
    assert c.created_at is not None


def test_persist_multiple_claims(db_session):
    chunk = _make_chunk(db_session)
    ecs = [
        _claim("First fact."),
        _claim("Second fact."),
        _claim("Third fact."),
    ]

    claims = persist_claims(db_session, chunk, ecs, extracted_by_model="model")

    assert len(claims) == 3
    assert [c.claim_text for c in claims] == [
        "First fact.",
        "Second fact.",
        "Third fact.",
    ]
    assert all(c.id is not None for c in claims)


def test_persist_empty_list_returns_empty(db_session):
    chunk = _make_chunk(db_session)

    claims = persist_claims(db_session, chunk, [], extracted_by_model="model")

    assert claims == []


# ---------------------------------------------------------------------------
# Duplicate handling
# ---------------------------------------------------------------------------

def test_duplicate_input_collapsed(db_session):
    chunk = _make_chunk(db_session)

    claims = persist_claims(
        db_session,
        chunk,
        [_claim("Same text."), _claim("Same text."), _claim("Different.")],
        extracted_by_model="model",
    )

    assert len(claims) == 2
    assert [c.claim_text for c in claims] == ["Same text.", "Different."]


def test_duplicate_after_whitespace_trim_collapsed(db_session):
    chunk = _make_chunk(db_session)

    claims = persist_claims(
        db_session,
        chunk,
        [_claim("Same text."), _claim("  Same text.  ")],
        extracted_by_model="model",
    )

    assert len(claims) == 1
    assert claims[0].claim_text == "Same text."


def test_first_occurrence_wins_with_different_confidence(db_session):
    # "First" and "Second" have the same hash (same text), different confidence.
    # The first occurrence's confidence must win.
    chunk = _make_chunk(db_session)

    claims = persist_claims(
        db_session,
        chunk,
        [
            _claim("Same text.", confidence=0.9),
            _claim("Same text.", confidence=0.3),
        ],
        extracted_by_model="model",
    )

    assert len(claims) == 1
    assert claims[0].confidence == 0.9


# ---------------------------------------------------------------------------
# Persist does NOT delete existing claims
# ---------------------------------------------------------------------------

def test_persist_does_not_delete_existing_claims(db_session):
    chunk = _make_chunk(db_session)

    first = persist_claims(
        db_session,
        chunk,
        [_claim("Old A."), _claim("Old B.")],
        extracted_by_model="model",
    )
    first_ids = {c.id for c in first}

    # Second call — different claims. Must not delete first's rows.
    second = persist_claims(
        db_session,
        chunk,
        [_claim("New X.")],
        extracted_by_model="model",
    )

    # All four rows should be present (2 from first call + 1 from second
    # actually — wait, "New X." isn't in first's set, so total = 3).
    surviving = (
        db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
    )
    surviving_ids = {c.id for c in surviving}
    assert first_ids.issubset(surviving_ids)
    assert {c.id for c in second}.issubset(surviving_ids)


def test_persist_twice_does_not_delete_first_call(db_session):
    # The milestone's specific concern: two calls, both succeed.
    chunk = _make_chunk(db_session)

    first = persist_claims(
        db_session, chunk, [_claim("A.")], extracted_by_model="m"
    )
    second = persist_claims(
        db_session, chunk, [_claim("B.")], extracted_by_model="m"
    )

    surviving = (
        db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
    )
    assert len(surviving) == 2
    assert {c.id for c in first + second} == {c.id for c in surviving}


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_unflushed_chunk_raises(db_session):
    chunk = DocumentChunk(document_id=1, chunk_index=0, content="x")

    with pytest.raises(ValueError, match="flushed"):
        persist_claims(
            db_session,
            chunk,
            [],
            extracted_by_model="m",
        )


def test_oversized_model_name_raises(db_session):
    chunk = _make_chunk(db_session)

    with pytest.raises(ValueError, match="100"):
        persist_claims(
            db_session,
            chunk,
            [_claim("A.")],
            extracted_by_model="m" * 101,
        )


def test_blank_claim_text_raises(db_session):
    chunk = _make_chunk(db_session)

    # Bypass ExtractedClaim's own validation using model_construct.
    # This simulates a case where an invalid claim reaches persist_claims
    # through some path that didn't go through the normal constructor.
    ec = ExtractedClaim.model_construct(
        claim_text="   ",
        document_id=1,
        chunk_index=0,
        confidence=0.9,
    )

    with pytest.raises(ValueError, match="empty"):
        persist_claims(
            db_session,
            chunk,
            [ec],
            extracted_by_model="m",
        )


# ---------------------------------------------------------------------------
# Transaction contract
# ---------------------------------------------------------------------------

def test_persist_does_not_commit(db_session):
    chunk = _make_chunk(db_session)

    persist_claims(
        db_session, chunk, [_claim("A claim.")], extracted_by_model="m"
    )

    db_session.rollback()

    assert (
        db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
        == []
    )