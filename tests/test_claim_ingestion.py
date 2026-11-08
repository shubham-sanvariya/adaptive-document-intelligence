from unittest.mock import patch

import pytest

from app.models import Claim, Document, DocumentChunk
from app.services.claim_ingestion import (
    compute_extraction_hash,
    ingest_chunk_claims,
)
from app.services.claims import ExtractedClaim
from app.services.errors import (
    OllamaBadResponseError,
    OllamaUnavailableError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk(db_session, content: str = "Employees get 20 days.") -> DocumentChunk:
    doc = Document(title="Doc", content="doc content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        content=content,
        embedding=None,
    )
    db_session.add(chunk)
    db_session.commit()
    db_session.refresh(chunk)
    return chunk


def _extracted(text: str = "Fact.") -> list[ExtractedClaim]:
    return [
        ExtractedClaim(
            claim_text=text,
            document_id=1,
            chunk_index=0,
            confidence=0.9,
        )
    ]


# ---------------------------------------------------------------------------
# 1. First extraction
# ---------------------------------------------------------------------------

def test_first_extraction_calls_extractor_and_persists(db_session):
    chunk = _make_chunk(db_session)
    expected_hash = compute_extraction_hash(
        chunk, model="m", prompt_version="v1"
    )

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("First fact."),
    ) as mock_extract:
        claims = ingest_chunk_claims(
            db_session, chunk, model="m", prompt_version="v1"
        )

    mock_extract.assert_called_once()
    assert len(claims) == 1
    assert claims[0].claim_text == "First fact."
    assert claims[0].chunk_id == chunk.id
    assert claims[0].id is not None

    db_session.refresh(chunk)
    assert chunk.extracted_claims_hash == expected_hash


# ---------------------------------------------------------------------------
# 2. Same inputs again — no extraction
# ---------------------------------------------------------------------------

def test_same_inputs_returns_existing_claims_without_extraction(db_session):
    chunk = _make_chunk(db_session)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ):
        first = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")
    first_ids = {c.id for c in first}

    with patch(
        "app.services.claim_ingestion.extract_claims",
    ) as mock_extract:
        second = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    mock_extract.assert_not_called()
    assert {c.id for c in second} == first_ids
    assert second[0].claim_text == "Fact."


def test_same_inputs_returns_claims_loaded_from_db(db_session):
    chunk = _make_chunk(db_session)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ):
        ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    # Force fresh read from DB, simulating a new request/session.
    db_session.expire_all()

    with patch(
        "app.services.claim_ingestion.extract_claims",
    ) as mock_extract:
        claims = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    mock_extract.assert_not_called()
    assert len(claims) == 1
    assert claims[0].claim_text == "Fact."


# ---------------------------------------------------------------------------
# 3. Content change → re-extract
# ---------------------------------------------------------------------------

def test_content_change_re_extracts(db_session):
    chunk = _make_chunk(db_session, content="Original.")

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Original fact."),
    ):
        first = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")
    first_ids = {c.id for c in first}

    chunk.content = "Updated."
    db_session.flush()

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Updated fact."),
    ) as mock_extract:
        second = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    mock_extract.assert_called_once()
    assert {c.id for c in second}.isdisjoint(first_ids)
    assert second[0].claim_text == "Updated fact."


# ---------------------------------------------------------------------------
# 4. Model change → re-extract
# ---------------------------------------------------------------------------

def test_model_change_re_extracts(db_session):
    chunk = _make_chunk(db_session)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ):
        first = ingest_chunk_claims(db_session, chunk, model="model-a", prompt_version="v1")
    first_ids = {c.id for c in first}

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ) as mock_extract:
        second = ingest_chunk_claims(db_session, chunk, model="model-b", prompt_version="v1")

    mock_extract.assert_called_once()
    assert {c.id for c in second}.isdisjoint(first_ids)


# ---------------------------------------------------------------------------
# 5. Prompt version change → re-extract
# ---------------------------------------------------------------------------

def test_prompt_version_change_re_extracts(db_session):
    chunk = _make_chunk(db_session)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ):
        first = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")
    first_ids = {c.id for c in first}

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ) as mock_extract:
        second = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v2")

    mock_extract.assert_called_once()
    assert {c.id for c in second}.isdisjoint(first_ids)


# ---------------------------------------------------------------------------
# 6. Empty extraction IS cached (the critical case)
# ---------------------------------------------------------------------------

def test_empty_extraction_caches_hash_and_skips_reextraction(db_session):
    """The milestone's key test: an extraction that legitimately produces
    zero claims must still update the hash, so we don't re-run extraction
    on every subsequent call."""
    chunk = _make_chunk(db_session)
    expected_hash = compute_extraction_hash(
        chunk, model="m", prompt_version="v1"
    )

    # First call — extraction returns [] (successful, zero claims).
    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=[],
    ) as mock_extract:
        claims = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    assert claims == []
    mock_extract.assert_called_once()

    # Hash was updated.
    db_session.refresh(chunk)
    assert chunk.extracted_claims_hash == expected_hash

    # Second call — must NOT invoke extraction.
    with patch(
        "app.services.claim_ingestion.extract_claims",
    ) as mock_extract2:
        claims2 = ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    mock_extract2.assert_not_called()
    assert claims2 == []


# ---------------------------------------------------------------------------
# 7a. Ollama unavailable → existing claims preserved, hash unchanged
# ---------------------------------------------------------------------------

def test_ollama_unavailable_preserves_state_after_rollback(db_session):
    chunk = _make_chunk(db_session, content="Original.")

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Original fact."),
    ):
        ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    # Commit the seed so it survives the rollback below.
    db_session.commit()

    original_hash = chunk.extracted_claims_hash
    original_ids = {
        c.id for c in db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
    }

    # Trigger re-extraction by changing content.
    chunk.content = "Changed."
    db_session.flush()

    with patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=OllamaUnavailableError("down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    db_session.rollback()

    surviving = (
        db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
    )
    assert {c.id for c in surviving} == original_ids
    db_session.refresh(chunk)
    assert chunk.extracted_claims_hash == original_hash

# ---------------------------------------------------------------------------
# 7b. Malformed LLM response → existing claims preserved
# ---------------------------------------------------------------------------

def test_malformed_response_preserves_state_after_rollback(db_session):
    chunk = _make_chunk(db_session, content="Original.")

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Original fact."),
    ):
        ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    db_session.commit()   # <-- the fix

    original_hash = chunk.extracted_claims_hash
    original_ids = {
        c.id for c in db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
    }

    chunk.content = "Changed."
    db_session.flush()

    with patch(
        "app.services.claim_ingestion.extract_claims",
        side_effect=OllamaBadResponseError("garbage"),
    ):
        with pytest.raises(OllamaBadResponseError):
            ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    db_session.rollback()

    surviving = (
        db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
    )
    assert {c.id for c in surviving} == original_ids
    db_session.refresh(chunk)
    assert chunk.extracted_claims_hash == original_hash

# ---------------------------------------------------------------------------
# 8. Persistence failure → rollback restores old claims
# ---------------------------------------------------------------------------

def test_persistence_failure_rollback_restores_old_claims(db_session):
    chunk = _make_chunk(db_session, content="Original.")

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Original fact."),
    ):
        ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    db_session.commit()   # <-- the fix

    original_hash = chunk.extracted_claims_hash
    original_ids = {
        c.id for c in db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
    }

    chunk.content = "Changed."
    db_session.flush()

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("New fact."),
    ), patch(
        "app.services.claim_ingestion.persist_claims",
        side_effect=RuntimeError("persist exploded"),
    ):
        with pytest.raises(RuntimeError):
            ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    db_session.rollback()

    surviving = (
        db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
    )
    assert {c.id for c in surviving} == original_ids
    db_session.refresh(chunk)
    assert chunk.extracted_claims_hash == original_hash

# ---------------------------------------------------------------------------
# 9. No internal commit — caller can roll back
# ---------------------------------------------------------------------------

def test_no_internal_commit(db_session):
    chunk = _make_chunk(db_session)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ):
        ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

    db_session.rollback()

    assert (
        db_session.query(Claim).filter(Claim.chunk_id == chunk.id).all()
        == []
    )
    db_session.refresh(chunk)
    assert chunk.extracted_claims_hash is None


# ---------------------------------------------------------------------------
# 10. Chunk without id → ValueError
# ---------------------------------------------------------------------------

def test_unflushed_chunk_raises(db_session):
    chunk = DocumentChunk(document_id=1, chunk_index=0, content="x")

    with pytest.raises(ValueError, match="flushed"):
        ingest_chunk_claims(db_session, chunk, model="m", prompt_version="v1")

def test_extract_claims_receives_model(db_session):
    """Model must be forwarded to extract_claims, not silently defaulted."""
    chunk = _make_chunk(db_session)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ) as mock_extract:
        ingest_chunk_claims(
            db_session, chunk, model="model-a", prompt_version="v1"
        )

    mock_extract.assert_called_once()
    _, kwargs = mock_extract.call_args
    assert kwargs["model"] == "model-a"


def test_persisted_claim_records_extracted_by_model(db_session):
    """The stored provenance must match the model that produced the claim."""
    chunk = _make_chunk(db_session)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ):
        claims = ingest_chunk_claims(
            db_session, chunk, model="model-a", prompt_version="v1"
        )

    assert len(claims) == 1
    assert claims[0].extracted_by_model == "model-a"


def test_reextraction_on_model_change_records_new_model(db_session):
    """When the model changes and triggers re-extraction, the new claims
    must carry the new model name — not the old one."""
    chunk = _make_chunk(db_session)

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ):
        ingest_chunk_claims(db_session, chunk, model="model-a", prompt_version="v1")

    with patch(
        "app.services.claim_ingestion.extract_claims",
        return_value=_extracted("Fact."),
    ):
        new_claims = ingest_chunk_claims(
            db_session, chunk, model="model-b", prompt_version="v1"
        )

    assert len(new_claims) == 1
    assert new_claims[0].extracted_by_model == "model-b"