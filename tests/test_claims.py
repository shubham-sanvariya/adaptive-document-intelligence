import pytest
from pydantic import ValidationError

from app.services.claims import ExtractedClaim


def test_valid_claim_constructs():
    claim = ExtractedClaim(
        claim_text="Employees receive 20 days of annual leave.",
        document_id=1,
        chunk_index=0,
        confidence=0.9,
    )

    assert claim.claim_text == "Employees receive 20 days of annual leave."
    assert claim.document_id == 1
    assert claim.chunk_index == 0
    assert claim.confidence == 0.9


def test_confidence_is_optional():
    claim = ExtractedClaim(
        claim_text="x",
        document_id=1,
        chunk_index=0,
    )
    assert claim.confidence is None


def test_empty_claim_text_rejected():
    with pytest.raises(ValidationError):
        ExtractedClaim(claim_text="", document_id=1, chunk_index=0)


def test_whitespace_only_claim_text_rejected():
    with pytest.raises(ValidationError):
        ExtractedClaim(claim_text="   \n\t", document_id=1, chunk_index=0)


def test_claim_text_is_stripped():
    claim = ExtractedClaim(
        claim_text="  Employees get 20 days.  ",
        document_id=1,
        chunk_index=0,
    )
    assert claim.claim_text == "Employees get 20 days."


def test_zero_document_id_rejected():
    with pytest.raises(ValidationError):
        ExtractedClaim(claim_text="x", document_id=0, chunk_index=0)


def test_negative_chunk_index_rejected():
    with pytest.raises(ValidationError):
        ExtractedClaim(claim_text="x", document_id=1, chunk_index=-1)


def test_confidence_below_zero_rejected():
    with pytest.raises(ValidationError):
        ExtractedClaim(claim_text="x", document_id=1, chunk_index=0, confidence=-0.1)


def test_confidence_above_one_rejected():
    with pytest.raises(ValidationError):
        ExtractedClaim(claim_text="x", document_id=1, chunk_index=0, confidence=1.1)


def test_confidence_boundaries_accepted():
    ExtractedClaim(claim_text="x", document_id=1, chunk_index=0, confidence=0.0)
    ExtractedClaim(claim_text="x", document_id=1, chunk_index=0, confidence=1.0)


def test_model_carries_no_orm_or_llm_dependency():
    # Ensures the model can be constructed and used without SQLAlchemy or Ollama.
    import app.services.claims as m
    import inspect

    source = inspect.getsource(m)
    assert "sqlalchemy" not in source.lower()
    assert "ollama" not in source.lower()
    assert "httpx" not in source.lower()