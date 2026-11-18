from unittest.mock import patch

import pytest

from app.services.claims import ExtractedClaim
from app.services.contradictions import Contradiction
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ec(text: str, document_id: int, chunk_index: int = 0, confidence: float = 0.9):
    return ExtractedClaim(
        claim_text=text,
        document_id=document_id,
        chunk_index=chunk_index,
        confidence=confidence,
    )


def _fake_contradiction(conf: float = 0.9) -> Contradiction:
    return Contradiction(
        claim_a=_ec("A text.", document_id=1),
        claim_b=_ec("B text.", document_id=2),
        explanation="they conflict",
        confidence=conf,
    )


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------

def test_detect_returns_contradictions(client, db_session):
    from app.models import Claim, Document, DocumentChunk
    import hashlib

    # Two documents, each with one claim.
    for i in (1, 2):
        doc = Document(title=f"D{i}", content="x")
        db_session.add(doc)
        db_session.commit()
        db_session.refresh(doc)

        chunk = DocumentChunk(
            document_id=doc.id, chunk_index=0, content="chunk", embedding=None,
        )
        db_session.add(chunk)
        db_session.flush()

        db_session.add(
            Claim(
                chunk_id=chunk.id,
                claim_text=f"Claim {i}",
                claim_hash=hashlib.sha256(f"Claim {i}".encode()).hexdigest(),
                confidence=0.9,
                extracted_by_model="m",
            )
        )
    db_session.commit()

    fake = _fake_contradiction()

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[fake],
    ):
        response = client.post(
            "/documents/contradictions/detect",
            json={},   # all defaults
        )

    assert response.status_code == 200
    body = response.json()
    assert body["detected"] is True
    assert len(body["contradictions"]) == 1
    c = body["contradictions"][0]
    assert c["claim_a"]["claim_text"] == "A text."
    assert c["claim_b"]["document_id"] == 2
    assert c["explanation"] == "they conflict"
    assert c["confidence"] == 0.9


def test_detect_returns_empty_when_no_contradictions(client, db_session):
    # No claims in DB.
    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        response = client.post("/documents/contradictions/detect", json={})

    assert response.status_code == 200
    body = response.json()
    assert body["detected"] is False
    assert body["contradictions"] == []
    mock_detect.assert_not_called()


# ---------------------------------------------------------------------------
# Document scoping
# ---------------------------------------------------------------------------

def test_detect_nonexistent_document_returns_404(client):
    response = client.post(
        "/documents/contradictions/detect",
        json={"document_id": 999_999},
    )

    assert response.status_code == 404


def test_detect_with_document_id_scopes_retrieval(client, db_session):
    from app.models import Document

    doc = Document(title="Only doc", content="x")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[],
    ):
        response = client.post(
            "/documents/contradictions/detect",
            json={"document_id": doc.id},
        )

    assert response.status_code == 200
    assert response.json()["detected"] is False


# ---------------------------------------------------------------------------
# Request validation
# ---------------------------------------------------------------------------

def test_detect_invalid_max_pairs_returns_422(client):
    assert (
        client.post(
            "/documents/contradictions/detect",
            json={"max_pairs": 0},
        ).status_code == 422
    )

    assert (
        client.post(
            "/documents/contradictions/detect",
            json={"max_pairs": 201},
        ).status_code == 422
    )


def test_detect_invalid_min_confidence_returns_422(client):
    assert (
        client.post(
            "/documents/contradictions/detect",
            json={"min_confidence": 1.5},
        ).status_code == 422
    )

    assert (
        client.post(
            "/documents/contradictions/detect",
            json={"min_confidence": -0.1},
        ).status_code == 422
    )


# ---------------------------------------------------------------------------
# Service-level errors
# ---------------------------------------------------------------------------

def test_detect_max_pairs_exceeded_returns_400(client, db_session):
    from app.models import Claim, Document, DocumentChunk
    import hashlib

    # 6 + 5 claims across 2 docs = 30 eligible pairs.
    for i, n in (("A", 6), ("B", 5)):
        doc = Document(title=i, content="x")
        db_session.add(doc)
        db_session.commit()
        db_session.refresh(doc)

        chunk = DocumentChunk(
            document_id=doc.id, chunk_index=0, content="chunk", embedding=None,
        )
        db_session.add(chunk)
        db_session.flush()

        for j in range(n):
            text = f"{i}{j}"
            db_session.add(
                Claim(
                    chunk_id=chunk.id,
                    claim_text=text,
                    claim_hash=hashlib.sha256(text.encode()).hexdigest(),
                    confidence=0.9,
                    extracted_by_model="m",
                )
            )
    db_session.commit()

    response = client.post(
        "/documents/contradictions/detect",
        json={"max_pairs": 20},
    )

    assert response.status_code == 400
    assert "exceeds max_pairs" in response.json()["detail"]


def test_detect_ollama_unavailable_returns_503(client, db_session):
    from app.models import Claim, Document, DocumentChunk
    import hashlib

    for i in (1, 2):
        doc = Document(title=f"D{i}", content="x")
        db_session.add(doc)
        db_session.commit()
        db_session.refresh(doc)

        chunk = DocumentChunk(
            document_id=doc.id, chunk_index=0, content="chunk", embedding=None,
        )
        db_session.add(chunk)
        db_session.flush()

        db_session.add(
            Claim(
                chunk_id=chunk.id,
                claim_text=f"C{i}",
                claim_hash=hashlib.sha256(f"C{i}".encode()).hexdigest(),
                confidence=0.9,
                extracted_by_model="m",
            )
        )
    db_session.commit()

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        side_effect=OllamaUnavailableError("down"),
    ):
        response = client.post("/documents/contradictions/detect", json={})

    assert response.status_code == 503


def test_detect_ollama_bad_response_returns_502(client, db_session):
    # Same seeding as above; simplified here.
    from app.models import Claim, Document, DocumentChunk
    import hashlib

    for i in (1, 2):
        doc = Document(title=f"D{i}", content="x")
        db_session.add(doc)
        db_session.commit()
        db_session.refresh(doc)

        chunk = DocumentChunk(
            document_id=doc.id, chunk_index=0, content="chunk", embedding=None,
        )
        db_session.add(chunk)
        db_session.flush()

        db_session.add(
            Claim(
                chunk_id=chunk.id,
                claim_text=f"C{i}",
                claim_hash=hashlib.sha256(f"C{i}".encode()).hexdigest(),
                confidence=0.9,
                extracted_by_model="m",
            )
        )
    db_session.commit()

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        side_effect=OllamaBadResponseError("garbage"),
    ):
        response = client.post("/documents/contradictions/detect", json={})

    assert response.status_code == 502