from unittest.mock import patch

import hashlib

import pytest

from app.models import Claim, Document, DocumentChunk
from app.services.claims import ExtractedClaim
from app.services.contradiction_service import (
    _is_eligible,
    _same_claim,
    _select_pairs,
    find_contradictions,
)
from app.services.contradictions import Contradiction


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_document(
    db_session,
    claim_texts: list[str],
    *,
    chunk_assignment: list[int] | None = None,
    title: str = "Doc",
) -> Document:
    """Create a document with chunks and claims.

    ``chunk_assignment[i]`` says which chunk claim i belongs to.
    Defaults to one chunk (index 0) for all claims.
    """
    if chunk_assignment is None:
        chunk_assignment = [0] * len(claim_texts)

    doc = Document(title=title, content="x")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunks_by_index: dict[int, DocumentChunk] = {}
    for idx in sorted(set(chunk_assignment)):
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=idx,
            content=f"chunk {idx}",
            embedding=None,
        )
        db_session.add(chunk)
        db_session.flush()
        chunks_by_index[idx] = chunk

    for text, idx in zip(claim_texts, chunk_assignment):
        db_session.add(
            Claim(
                chunk_id=chunks_by_index[idx].id,
                claim_text=text,
                claim_hash=hashlib.sha256(text.strip().encode()).hexdigest(),
                confidence=0.9,
                extracted_by_model="m",
            )
        )

    db_session.commit()
    return doc


def _ec(
    text: str = "Fact.",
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


def _fake_contradiction(
    doc_a_id: int,
    doc_b_id: int,
    *,
    confidence: float = 0.9,
) -> Contradiction:
    return Contradiction(
        claim_a=_ec("a", document_id=doc_a_id),
        claim_b=_ec("b", document_id=doc_b_id),
        explanation="conflict",
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# _same_claim
# ---------------------------------------------------------------------------

def test_same_claim_true_for_identical_source_and_text():
    a = _ec("Same.", document_id=1, chunk_index=0)
    b = _ec("Same.", document_id=1, chunk_index=0)
    assert _same_claim(a, b) is True


def test_same_claim_false_for_different_text():
    a = _ec("A.", document_id=1, chunk_index=0)
    b = _ec("B.", document_id=1, chunk_index=0)
    assert _same_claim(a, b) is False


def test_same_claim_false_for_different_chunk():
    a = _ec("Same.", document_id=1, chunk_index=0)
    b = _ec("Same.", document_id=1, chunk_index=1)
    assert _same_claim(a, b) is False


def test_same_claim_false_for_different_document():
    a = _ec("Same.", document_id=1, chunk_index=0)
    b = _ec("Same.", document_id=2, chunk_index=0)
    assert _same_claim(a, b) is False


# ---------------------------------------------------------------------------
# _is_eligible — truth table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "a_kw, b_kw, include_same_document, expected",
    [
        # Same claim
        ({"document_id": 1, "chunk_index": 0, "text": "Same"},
         {"document_id": 1, "chunk_index": 0, "text": "Same"},
         False, False),
        ({"document_id": 1, "chunk_index": 0, "text": "Same"},
         {"document_id": 1, "chunk_index": 0, "text": "Same"},
         True, False),
        # Different documents
        ({"document_id": 1, "chunk_index": 0},
         {"document_id": 2, "chunk_index": 0},
         False, True),
        ({"document_id": 1, "chunk_index": 0},
         {"document_id": 2, "chunk_index": 0},
         True, True),
        # Same doc, different chunk
        ({"document_id": 1, "chunk_index": 0},
         {"document_id": 1, "chunk_index": 1},
         False, False),
        ({"document_id": 1, "chunk_index": 0},
         {"document_id": 1, "chunk_index": 1},
         True, True),
        # Same doc, same chunk, different text
        ({"document_id": 1, "chunk_index": 0, "text": "A"},
         {"document_id": 1, "chunk_index": 0, "text": "B"},
         False, False),
        ({"document_id": 1, "chunk_index": 0, "text": "A"},
         {"document_id": 1, "chunk_index": 0, "text": "B"},
         True, False),
    ],
)
def test_is_eligible_matrix(a_kw, b_kw, include_same_document, expected):
    a = _ec(**a_kw)
    b = _ec(**b_kw)
    assert _is_eligible(a, b, include_same_document=include_same_document) is expected


# ---------------------------------------------------------------------------
# _select_pairs — canonical order and eligibility
# ---------------------------------------------------------------------------

def test_select_pairs_canonical_order():
    a = _ec("A", document_id=1, chunk_index=0)
    b = _ec("B", document_id=1, chunk_index=1)
    c = _ec("C", document_id=2, chunk_index=0)

    pairs = _select_pairs([a, b, c], include_same_document=True)

    # Canonical combinations order: (a,b), (a,c), (b,c)
    assert pairs == [(a, b), (a, c), (b, c)]


def test_select_pairs_filters_same_document_by_default():
    a = _ec("A", document_id=1, chunk_index=0)
    b = _ec("B", document_id=1, chunk_index=1)
    c = _ec("C", document_id=2, chunk_index=0)

    pairs = _select_pairs([a, b, c], include_same_document=False)

    # Only (a,c) and (b,c) are cross-document; (a,b) is filtered.
    assert pairs == [(a, c), (b, c)]


def test_select_pairs_skips_same_chunk():
    a = _ec("A", document_id=1, chunk_index=0)
    b = _ec("B", document_id=1, chunk_index=0)  # same chunk as a

    pairs = _select_pairs([a, b], include_same_document=True)

    # Same doc, same chunk → never eligible.
    assert pairs == []


def test_select_pairs_skips_identical_claims():
    a = _ec("Same.", document_id=1, chunk_index=0)
    b = _ec("Same.", document_id=1, chunk_index=0)

    pairs = _select_pairs([a, b], include_same_document=True)

    assert pairs == []


def test_select_pairs_empty_input():
    assert _select_pairs([], include_same_document=False) == []
    assert _select_pairs([_ec()], include_same_document=False) == []


# ---------------------------------------------------------------------------
# find_contradictions — happy paths
# ---------------------------------------------------------------------------

def test_cross_document_comparison_included(db_session):
    doc_a = _make_document(db_session, ["A fact."], title="A")
    doc_b = _make_document(db_session, ["B fact."], title="B")

    fake = _fake_contradiction(doc_a.id, doc_b.id)

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[fake],
    ) as mock_detect:
        result = find_contradictions(db_session)

    assert result == [fake]
    # Verify the detector was called with explicit pairs.
    _, kwargs = mock_detect.call_args
    assert kwargs["pairs"] is not None
    assert len(kwargs["pairs"]) == 1


def test_detector_receives_pairs_kwarg(db_session):
    doc_a = _make_document(db_session, ["A1.", "A2."], title="A")
    doc_b = _make_document(db_session, ["B1.", "B2."], title="B")

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[],
    ) as mock_detect:
        find_contradictions(db_session)

    _, kwargs = mock_detect.call_args
    supplied_pairs = kwargs["pairs"]
    # 2 × 2 = 4 cross-document pairs.
    assert len(supplied_pairs) == 4
    # Every pair is cross-document.
    for a, b in supplied_pairs:
        assert a.document_id != b.document_id


# ---------------------------------------------------------------------------
# Same-document behavior
# ---------------------------------------------------------------------------

def test_same_document_excluded_by_default(db_session):
    """Same-document pairs are excluded — detector is never called."""
    _make_document(
        db_session,
        ["Claim 1.", "Claim 2."],
        chunk_assignment=[0, 1],  # different chunks, same document
    )

    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        result = find_contradictions(db_session)

    assert result == []
    mock_detect.assert_not_called()


def test_same_document_included_when_enabled(db_session):
    doc = _make_document(
        db_session,
        ["Claim 1.", "Claim 2."],
        chunk_assignment=[0, 1],
    )

    fake = _fake_contradiction(doc.id, doc.id)

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[fake],
    ) as mock_detect:
        result = find_contradictions(db_session, include_same_document=True)

    assert result == [fake]
    _, kwargs = mock_detect.call_args
    assert len(kwargs["pairs"]) == 1


def test_same_chunk_claims_never_eligible(db_session):
    """Same-chunk claims are excluded regardless of include_same_document."""
    _make_document(
        db_session,
        ["A.", "B."],
        chunk_assignment=[0, 0],  # both in chunk 0
    )

    # Default: same-document excluded anyway.
    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        result = find_contradictions(db_session)
    assert result == []
    mock_detect.assert_not_called()

    # Even with include_same_document=True, same-chunk pairs are ineligible.
    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        result = find_contradictions(db_session, include_same_document=True)
    assert result == []
    mock_detect.assert_not_called()


# ---------------------------------------------------------------------------
# Duplicate text
# ---------------------------------------------------------------------------

def test_identical_text_across_documents_compared(db_session):
    _make_document(db_session, ["Same text."], title="A")
    _make_document(db_session, ["Same text."], title="B")

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[],
    ) as mock_detect:
        find_contradictions(db_session)

    _, kwargs = mock_detect.call_args
    supplied_pairs = kwargs["pairs"]
    assert len(supplied_pairs) == 1
    assert supplied_pairs[0][0].claim_text == "Same text."
    assert supplied_pairs[0][1].claim_text == "Same text."


# ---------------------------------------------------------------------------
# Empty / single-claim datasets
# ---------------------------------------------------------------------------

def test_empty_database_returns_empty(db_session):
    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        result = find_contradictions(db_session)

    assert result == []
    mock_detect.assert_not_called()


def test_single_claim_returns_empty(db_session):
    _make_document(db_session, ["Only one."])

    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        result = find_contradictions(db_session)

    assert result == []
    mock_detect.assert_not_called()


# ---------------------------------------------------------------------------
# Document-specific retrieval
# ---------------------------------------------------------------------------

def test_document_id_filter_restricts_retrieval(db_session):
    doc_a = _make_document(db_session, ["A claim."], title="A")
    _make_document(db_session, ["B claim."], title="B")

    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        find_contradictions(db_session, document_id=doc_a.id)

    # Only one claim retrieved (from doc_a) → len < 2 → short-circuits.
    mock_detect.assert_not_called()


# ---------------------------------------------------------------------------
# Pair-limit enforcement (counts eligible pairs)
# ---------------------------------------------------------------------------

def test_pair_limit_exceeded_raises(db_session):
    # 6 claims from A, 5 from B → 30 cross-document eligible pairs.
    _make_document(db_session, [f"A{i}." for i in range(6)], title="A")
    _make_document(db_session, [f"B{i}." for i in range(5)], title="B")

    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        with pytest.raises(ValueError, match="30 eligible pairs"):
            find_contradictions(db_session, max_pairs=20)

    mock_detect.assert_not_called()


def test_pair_limit_exactly_at_boundary(db_session):
    # 5 + 5 = 25 cross-document eligible pairs.
    _make_document(db_session, [f"A{i}." for i in range(5)], title="A")
    _make_document(db_session, [f"B{i}." for i in range(5)], title="B")

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[],
    ) as mock_detect:
        find_contradictions(db_session, max_pairs=25)

    mock_detect.assert_called_once()


def test_single_document_does_not_trip_max_pairs(db_session):
    """A single document with many claims has 0 eligible pairs when
    include_same_document=False, so max_pairs is never exceeded."""
    _make_document(db_session, [f"C{i}." for i in range(15)], title="A")

    with patch(
        "app.services.contradiction_service.detect_contradictions",
    ) as mock_detect:
        result = find_contradictions(db_session)   # default max_pairs=50

    assert result == []
    mock_detect.assert_not_called()


# ---------------------------------------------------------------------------
# Confidence filtering / forwarding
# ---------------------------------------------------------------------------

def test_min_confidence_passed_to_detector(db_session):
    _make_document(db_session, ["A."], title="A")
    _make_document(db_session, ["B."], title="B")

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[],
    ) as mock_detect:
        find_contradictions(db_session, min_confidence=0.85)

    _, kwargs = mock_detect.call_args
    assert kwargs["min_confidence"] == 0.85


def test_max_pairs_passed_to_detector(db_session):
    _make_document(db_session, ["A."], title="A")
    _make_document(db_session, ["B."], title="B")

    with patch(
        "app.services.contradiction_service.detect_contradictions",
        return_value=[],
    ) as mock_detect:
        find_contradictions(db_session, max_pairs=20)

    _, kwargs = mock_detect.call_args
    assert kwargs["max_pairs"] == 20


def test_min_confidence_out_of_range_raises(db_session):
    _make_document(db_session, ["A."], title="A")

    with pytest.raises(ValueError, match="min_confidence"):
        find_contradictions(db_session, min_confidence=1.5)

    with pytest.raises(ValueError, match="min_confidence"):
        find_contradictions(db_session, min_confidence=-0.1)