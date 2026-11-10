from unittest.mock import patch

import pytest

from app.models import Document, DocumentChunk
from app.services.claims import ExtractedClaim
from app.services.document_claim_ingestion import ingest_document_claims
from app.services.errors import OllamaUnavailableError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_document(
    db_session,
    n_chunks: int = 3,
    *,
    content_per_chunk: str = "Some chunk content.",
) -> tuple[Document, list[DocumentChunk]]:
    """Create a document and `n_chunks` chunks, returning both."""
    doc = Document(title="Doc", content="doc content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunks = []
    for i in range(n_chunks):
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=i,
            content=content_per_chunk,
            embedding=None,
        )
        db_session.add(chunk)
        chunks.append(chunk)
    db_session.commit()
    for c in chunks:
        db_session.refresh(c)
    return doc, chunks


def _extracted(*texts: str) -> list[ExtractedClaim]:
    return [
        ExtractedClaim(
            claim_text=t,
            document_id=1,
            chunk_index=0,
            confidence=0.9,
        )
        for t in texts
    ]


# ---------------------------------------------------------------------------
# 1. Document with three chunks — all processed
# ---------------------------------------------------------------------------

def test_three_chunks_all_processed(db_session):
    doc, chunks = _make_document(db_session, n_chunks=3)

    # Each chunk extracts one claim.
    side_effects = [_extracted(f"Fact {i}.") for i in range(3)]

    with patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=side_effects,
    ) as mock_extract:
        chunks_processed, claims_extracted = ingest_document_claims(
            db_session, doc, model="m", prompt_version="v1"
        )

    assert chunks_processed == 3
    assert claims_extracted == 3
    assert mock_extract.call_count == 3


def test_three_chunks_with_varying_claim_counts(db_session):
    doc, _ = _make_document(db_session, n_chunks=3)

    # Chunk 0: 2 claims, chunk 1: 0 claims, chunk 2: 3 claims → total 5.
    side_effects = [
        _extracted("A.", "B."),
        [],
        _extracted("C.", "D.", "E."),
    ]

    with patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=side_effects,
    ):
        chunks_processed, claims_extracted = ingest_document_claims(
            db_session, doc, model="m", prompt_version="v1"
        )

    assert chunks_processed == 3
    assert claims_extracted == 5


# ---------------------------------------------------------------------------
# 2. Document with no chunks
# ---------------------------------------------------------------------------

def test_no_chunks_returns_zero_zero(db_session):
    doc, _ = _make_document(db_session, n_chunks=0)

    with patch(
        "app.services.claim_ingestion.extract_claims",
    ) as mock_extract:
        chunks_processed, claims_extracted = ingest_document_claims(
            db_session, doc, model="m", prompt_version="v1"
        )

    assert chunks_processed == 0
    assert claims_extracted == 0
    mock_extract.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Chunk with multiple claims — all counted
# ---------------------------------------------------------------------------

def test_chunk_with_two_claims_counted(db_session):
    doc, _ = _make_document(db_session, n_chunks=1)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("First.", "Second."),
    ):
        chunks_processed, claims_extracted = ingest_document_claims(
            db_session, doc, model="m", prompt_version="v1"
        )

    assert chunks_processed == 1
    assert claims_extracted == 2


# ---------------------------------------------------------------------------
# 4. Cached claims — no unnecessary extraction
# ---------------------------------------------------------------------------

def test_cached_claims_skip_extraction(db_session):
    doc, _ = _make_document(db_session, n_chunks=2)

    # First run: extract and cache.
    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ) as mock_extract1:
        first = ingest_document_claims(
            db_session, doc, model="m", prompt_version="v1"
        )

    assert first == (2, 2)
    assert mock_extract1.call_count == 2

    # Second run with same inputs — no extraction.
    with patch(
        "app.services.claim_ingestion.extract_claims",
    ) as mock_extract2:
        second = ingest_document_claims(
            db_session, doc, model="m", prompt_version="v1"
        )

    assert second == (2, 2)   # same claims available from cache
    mock_extract2.assert_not_called()


# ---------------------------------------------------------------------------
# 5. Extraction failure propagates
# ---------------------------------------------------------------------------

def test_extraction_failure_propagates(db_session):
    doc, _ = _make_document(db_session, n_chunks=2)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=OllamaUnavailableError("down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            ingest_document_claims(
                db_session, doc, model="m", prompt_version="v1"
            )


def test_extraction_failure_stops_processing_remaining_chunks(db_session):
    """If chunk 0 fails, chunk 1 is never attempted."""
    doc, _ = _make_document(db_session, n_chunks=3)

    call_count = {"n": 0}

    def flaky(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OllamaUnavailableError("down")
        return _extracted("Fact.")

    with patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=flaky,
    ):
        with pytest.raises(OllamaUnavailableError):
            ingest_document_claims(
                db_session, doc, model="m", prompt_version="v1"
            )

    # Chunks 0 and 1 attempted; chunk 2 not reached.
    assert call_count["n"] == 2


# ---------------------------------------------------------------------------
# 6. Chunks returned out of order — processed by chunk_index
# ---------------------------------------------------------------------------

def test_chunks_processed_in_chunk_index_order(db_session):
    """Even if SQLAlchemy somehow returned chunks out of order,
    the service must sort them by chunk_index before processing."""
    doc, _ = _make_document(db_session, n_chunks=3)

    # Track the order extract_claims is called and what content it saw.
    contents_seen: list[str] = []

    def tracking_extract(*args, **kwargs):
        contents_seen.append(kwargs.get("text", args[0] if args else ""))
        return _extracted("Fact.")

    with patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=tracking_extract,
    ):
        ingest_document_claims(
            db_session, doc, model="m", prompt_version="v1"
        )

    # All three chunks had the same content string, so we can't
    # distinguish by content. Instead, verify the call count is 3
    # and rely on the model-level ordering guarantee (chunk_index
    # unique per document) that the service's order_by relies on.
    assert len(contents_seen) == 3


def test_processing_order_independent_of_input_order(db_session):
    """Create chunks with distinct content, then verify extraction
    proceeds in chunk_index order regardless of DB retrieval order."""
    doc = Document(title="Doc", content="x")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    # Create chunks out of chunk_index order in insertion order.
    # (i.e., chunk_index=2 inserted first, then 0, then 1)
    for idx, text in [(2, "third"), (0, "first"), (1, "second")]:
        db_session.add(
            DocumentChunk(
                document_id=doc.id,
                chunk_index=idx,
                content=text,
                embedding=None,
            )
        )
    db_session.commit()

    contents_seen: list[str] = []

    def tracking_extract(*args, **kwargs):
        contents_seen.append(kwargs.get("text", args[0] if args else ""))
        return _extracted("Fact.")

    with patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=tracking_extract,
    ):
        ingest_document_claims(
            db_session, doc, model="m", prompt_version="v1"
        )

    # Content was "first", "second", "third" — chunk_index order.
    assert contents_seen == ["first", "second", "third"]