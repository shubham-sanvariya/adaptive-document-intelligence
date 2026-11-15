import pytest

from app.models import Claim, Document, DocumentChunk
from app.services.claim_retrieval import retrieve_claims


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_document_with_claims(
    db_session,
    claims_spec: list[tuple[int, list[tuple[str, float | None]]]],
    *,
    title: str = "Doc",
) -> tuple[Document, list[DocumentChunk]]:
    """Create a document with chunks + claims per spec.

    claims_spec: [(chunk_index, [(claim_text, confidence), ...]), ...]
    """
    doc = Document(title=title, content="doc content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunks = []
    for chunk_index, claim_specs in claims_spec:
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=chunk_index,
            content=f"chunk {chunk_index}",
            embedding=None,
        )
        db_session.add(chunk)
        db_session.flush()

        for text, conf in claim_specs:
            import hashlib
            claim = Claim(
                chunk_id=chunk.id,
                claim_text=text,
                claim_hash=hashlib.sha256(text.strip().encode("utf-8")).hexdigest(),
                confidence=conf,
                extracted_by_model="test-model",
            )
            db_session.add(claim)

        chunks.append(chunk)

    db_session.commit()
    for c in chunks:
        db_session.refresh(c)
    return doc, chunks


# ---------------------------------------------------------------------------
# Empty database
# ---------------------------------------------------------------------------

def test_empty_database_returns_empty_list(db_session):
    assert retrieve_claims(db_session) == []


# ---------------------------------------------------------------------------
# Single document, single chunk, single claim
# ---------------------------------------------------------------------------

def test_single_claim_retrieved(db_session):
    doc, _ = _make_document_with_claims(
        db_session, [(0, [("Employees get 20 days.", 0.9)])]
    )

    claims = retrieve_claims(db_session)

    assert len(claims) == 1
    assert claims[0].claim_text == "Employees get 20 days."
    assert claims[0].document_id == doc.id
    assert claims[0].chunk_index == 0
    assert claims[0].confidence == 0.9


# ---------------------------------------------------------------------------
# Document filter
# ---------------------------------------------------------------------------

def test_filter_by_document_id(db_session):
    doc_a, _ = _make_document_with_claims(
        db_session, [(0, [("Doc A fact.", 0.9)])], title="A"
    )
    doc_b, _ = _make_document_with_claims(
        db_session, [(0, [("Doc B fact.", 0.9)])], title="B"
    )

    only_a = retrieve_claims(db_session, document_id=doc_a.id)

    assert len(only_a) == 1
    assert only_a[0].document_id == doc_a.id
    assert only_a[0].claim_text == "Doc A fact."


def test_filter_by_nonexistent_document_returns_empty(db_session):
    _make_document_with_claims(
        db_session, [(0, [("Fact.", 0.9)])], title="A"
    )

    assert retrieve_claims(db_session, document_id=999_999) == []


# ---------------------------------------------------------------------------
# Confidence preservation
# ---------------------------------------------------------------------------

def test_null_confidence_preserved(db_session):
    _make_document_with_claims(
        db_session, [(0, [("Fact.", None)])]
    )

    claims = retrieve_claims(db_session)

    assert len(claims) == 1
    assert claims[0].confidence is None


def test_mixed_confidence_values_preserved(db_session):
    _make_document_with_claims(
        db_session,
        [(0, [("A.", 0.9), ("B.", 0.5), ("C.", None)])],
    )

    claims = retrieve_claims(db_session)

    assert len(claims) == 3
    assert [c.confidence for c in claims] == [0.9, 0.5, None]


def test_boundary_confidences_preserved(db_session):
    _make_document_with_claims(
        db_session,
        [(0, [("Zero.", 0.0), ("One.", 1.0)])],
    )

    claims = retrieve_claims(db_session)

    assert [c.confidence for c in claims] == [0.0, 1.0]


# ---------------------------------------------------------------------------
# Deterministic ordering
# ---------------------------------------------------------------------------

def test_ordering_within_single_chunk(db_session):
    """Multiple claims in one chunk → ordered by Claim.id (insertion order)."""
    _make_document_with_claims(
        db_session,
        [(0, [("First.", 0.9), ("Second.", 0.8), ("Third.", 0.7)])],
    )

    claims = retrieve_claims(db_session)

    assert [c.claim_text for c in claims] == ["First.", "Second.", "Third."]


def test_ordering_across_chunks(db_session):
    """Chunks ordered by chunk_index, regardless of insertion order."""
    # Insert chunks out of chunk_index order to prove ordering is by chunk_index.
    doc = Document(title="Doc", content="x")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    import hashlib

    for idx, text in [(2, "third chunk"), (0, "first chunk"), (1, "second chunk")]:
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=idx,
            content=text,
            embedding=None,
        )
        db_session.add(chunk)
        db_session.flush()
        db_session.add(
            Claim(
                chunk_id=chunk.id,
                claim_text=f"claim in {text}",
                claim_hash=hashlib.sha256(f"claim in {text}".encode()).hexdigest(),
                confidence=0.9,
                extracted_by_model="m",
            )
        )
    db_session.commit()

    claims = retrieve_claims(db_session)

    assert [c.chunk_index for c in claims] == [0, 1, 2]
    assert [c.claim_text for c in claims] == [
        "claim in first chunk",
        "claim in second chunk",
        "claim in third chunk",
    ]


def test_ordering_across_documents(db_session):
    """Documents ordered by document_id (which follows insertion order for SERIAL)."""
    doc_a, _ = _make_document_with_claims(
        db_session, [(0, [("A1.", 0.9)])], title="A"
    )
    doc_b, _ = _make_document_with_claims(
        db_session, [(0, [("B1.", 0.9)])], title="B"
    )

    claims = retrieve_claims(db_session)

    # doc_a.id < doc_b.id (created first)
    assert [c.document_id for c in claims] == [doc_a.id, doc_b.id]
    assert [c.claim_text for c in claims] == ["A1.", "B1."]


def test_full_ordering_sequence(db_session):
    """Multiple documents, multiple chunks, multiple claims — verify the
    complete sequence (document_id, then chunk_index, then insertion order)."""
    # Document A: 2 chunks; chunk 0 has 2 claims, chunk 1 has 1.
    doc_a, _ = _make_document_with_claims(
        db_session,
        [
            (0, [("A0a.", 0.9), ("A0b.", 0.8)]),
            (1, [("A1a.", 0.7)]),
        ],
        title="A",
    )

    # Document B: 1 chunk with 2 claims.
    doc_b, _ = _make_document_with_claims(
        db_session,
        [(0, [("B0a.", 0.6), ("B0b.", 0.5)])],
        title="B",
    )

    claims = retrieve_claims(db_session)

    # Total: 3 + 2 = 5
    assert len(claims) == 5

    # Expected sequence: A0a, A0b, A1a, B0a, B0b
    assert [c.claim_text for c in claims] == [
        "A0a.", "A0b.", "A1a.",  # doc A, chunks 0→1, insertion order within chunk
        "B0a.", "B0b.",          # doc B
    ]
    assert [c.document_id for c in claims] == [
        doc_a.id, doc_a.id, doc_a.id, doc_b.id, doc_b.id,
    ]
    assert [c.chunk_index for c in claims] == [0, 0, 1, 0, 0]


def test_ordering_is_stable_across_calls(db_session):
    """Calling retrieve_claims twice produces identical sequences."""
    _make_document_with_claims(
        db_session,
        [(0, [("A.", 0.9), ("B.", 0.8)])],
    )
    _make_document_with_claims(
        db_session,
        [(0, [("C.", 0.7)])],
    )

    first = retrieve_claims(db_session)
    second = retrieve_claims(db_session)

    assert [c.claim_text for c in first] == [c.claim_text for c in second]
    assert [c.document_id for c in first] == [c.document_id for c in second]


# ---------------------------------------------------------------------------
# Architectural boundary
# ---------------------------------------------------------------------------

def test_retrieval_does_not_call_ollama(db_session):
    """Sanity check: retrieve_claims must be a pure data retrieval, no LLM."""
    from unittest.mock import patch

    _make_document_with_claims(
        db_session, [(0, [("Fact.", 0.9)])]
    )

    with patch(
        "app.services.claim_extraction.httpx.post",
    ) as mock_post, patch(
        "app.services.claim_ingestion.extract_claims",
    ) as mock_extract:
        retrieve_claims(db_session)

    mock_post.assert_not_called()
    mock_extract.assert_not_called()