import hashlib

import pytest
from sqlalchemy.exc import IntegrityError

from app.models import Claim, Document, DocumentChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _claim_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _make_document(db_session, title: str = "Doc") -> Document:
    doc = Document(title=title, content="content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


def _make_chunk(
    db_session,
    document: Document,
    chunk_index: int = 0,
    content: str = "chunk content",
) -> DocumentChunk:
    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=chunk_index,
        content=content,
        embedding=None,
    )
    db_session.add(chunk)
    db_session.commit()
    db_session.refresh(chunk)
    return chunk


def _make_claim(
    db_session,
    chunk: DocumentChunk,
    claim_text: str,
    *,
    confidence: float | None = 0.9,
    model: str = "gemma4:latest-64k",
) -> Claim:
    claim = Claim(
        chunk_id=chunk.id,
        claim_text=claim_text,
        claim_hash=_claim_hash(claim_text),
        confidence=confidence,
        extracted_by_model=model,
    )
    db_session.add(claim)
    db_session.commit()
    db_session.refresh(claim)
    return claim


# ---------------------------------------------------------------------------
# 1. Create a claim associated with a chunk
# ---------------------------------------------------------------------------

def test_create_claim_for_chunk(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)

    claim = _make_claim(db_session, chunk, "Employees get 20 days.")

    assert claim.id is not None
    assert claim.chunk_id == chunk.id
    assert claim.claim_text == "Employees get 20 days."
    assert claim.claim_hash == _claim_hash("Employees get 20 days.")
    assert claim.confidence == 0.9
    assert claim.extracted_by_model == "gemma4:latest-64k"
    assert claim.created_at is not None


# ---------------------------------------------------------------------------
# 2. Access claims through chunk.claims
# ---------------------------------------------------------------------------

def test_claims_accessible_via_chunk(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)

    c1 = _make_claim(db_session, chunk, "First claim.")
    c2 = _make_claim(db_session, chunk, "Second claim.")

    db_session.expire_all()  # force reload from DB
    loaded = db_session.get(DocumentChunk, chunk.id)

    assert {c.id for c in loaded.claims} == {c1.id, c2.id}
    # Order is stable (by id) due to order_by="Claim.id".
    assert [c.id for c in loaded.claims] == sorted([c1.id, c2.id])


# ---------------------------------------------------------------------------
# 3. Access the source chunk through claim.chunk
# ---------------------------------------------------------------------------

def test_claim_navigates_back_to_chunk(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc, chunk_index=3)
    claim = _make_claim(db_session, chunk, "A fact.")

    db_session.expire_all()
    loaded = db_session.get(Claim, claim.id)

    assert loaded.chunk is not None
    assert loaded.chunk.id == chunk.id
    assert loaded.chunk.chunk_index == 3
    assert loaded.chunk.document_id == doc.id


# ---------------------------------------------------------------------------
# 4. Deleting a chunk removes its claims
# ---------------------------------------------------------------------------

def test_deleting_chunk_cascades_to_claims(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)
    claim = _make_claim(db_session, chunk, "Will be deleted.")

    claim_id = claim.id
    chunk_id = chunk.id

    db_session.delete(chunk)
    db_session.commit()

    # Chunk gone
    assert db_session.get(DocumentChunk, chunk_id) is None
    # Claim gone
    assert db_session.get(Claim, claim_id) is None


# ---------------------------------------------------------------------------
# 5. Duplicate claim hashes within a chunk are rejected
# ---------------------------------------------------------------------------

def test_duplicate_claim_hash_in_same_chunk_rejected(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)

    _make_claim(db_session, chunk, "Same text.")

    # Attempt duplicate (same text → same hash → same chunk_id)
    with pytest.raises(IntegrityError):
        _make_claim(db_session, chunk, "Same text.")


def test_duplicate_after_whitespace_trim_rejected(db_session):
    # "Same text." and "  Same text.  " normalize to the same hash.
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)

    _make_claim(db_session, chunk, "Same text.")

    with pytest.raises(IntegrityError):
        _make_claim(db_session, chunk, "  Same text.  ")


# ---------------------------------------------------------------------------
# 6. The same claim hash in different chunks is allowed
# ---------------------------------------------------------------------------

def test_same_claim_in_different_chunks_allowed(db_session):
    doc = _make_document(db_session)
    chunk1 = _make_chunk(db_session, doc, chunk_index=0)
    chunk2 = _make_chunk(db_session, doc, chunk_index=1)

    c1 = _make_claim(db_session, chunk1, "Shared text.")
    c2 = _make_claim(db_session, chunk2, "Shared text.")

    assert c1.id != c2.id
    assert c1.claim_hash == c2.claim_hash
    assert c1.chunk_id != c2.chunk_id


# ---------------------------------------------------------------------------
# 7. Confidence constraints reject values outside [0, 1]
# ---------------------------------------------------------------------------

def test_confidence_below_zero_rejected(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)

    with pytest.raises(IntegrityError):
        _make_claim(db_session, chunk, "x", confidence=-0.01)


def test_confidence_above_one_rejected(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)

    with pytest.raises(IntegrityError):
        _make_claim(db_session, chunk, "y", confidence=1.01)


def test_confidence_null_allowed(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)

    claim = _make_claim(db_session, chunk, "z", confidence=None)

    assert claim.confidence is None


def test_confidence_boundaries_allowed(db_session):
    doc = _make_document(db_session)
    chunk = _make_chunk(db_session, doc)

    _make_claim(db_session, chunk, "low", confidence=0.0)
    _make_claim(db_session, chunk, "high", confidence=1.0)