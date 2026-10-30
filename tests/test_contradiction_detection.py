import pytest

from app.services.claims import ExtractedClaim
from app.services.contradiction_detection import _LLMContradictionFinding, _generate_pairs, _validate_pair_coverage
from app.services.errors import OllamaBadResponseError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _claim(
    text: str = "Some fact.",
    document_id: int = 1,
    chunk_index: int = 0,
) -> ExtractedClaim:
    return ExtractedClaim(
        claim_text=text,
        document_id=document_id,
        chunk_index=chunk_index,
        confidence=0.9,
    )


def _claims(count: int) -> list[ExtractedClaim]:
    """Build `count` valid claims with unique positive document_ids."""
    return [
        _claim(f"claim {i}", document_id=i + 1)
        for i in range(count)
    ]


# ---------------------------------------------------------------------------
# Zero, one, two, three claims
# ---------------------------------------------------------------------------

def test_zero_claims_returns_empty_list():
    assert _generate_pairs([]) == []


def test_one_claim_returns_empty_list():
    assert _generate_pairs([_claim()]) == []


def test_two_claims_returns_single_pair():
    a = _claim("A")
    b = _claim("B")

    pairs = _generate_pairs([a, b])

    assert len(pairs) == 1
    assert pairs[0] == (a, b)


def test_three_claims_returns_three_pairs():
    a = _claim("A", document_id=1)
    b = _claim("B", document_id=2)
    c = _claim("C", document_id=3)

    pairs = _generate_pairs([a, b, c])

    assert len(pairs) == 3
    assert pairs[0] == (a, b)
    assert pairs[1] == (a, c)
    assert pairs[2] == (b, c)


def test_four_claims_returns_six_pairs():
    claims = _claims(4)

    pairs = _generate_pairs(claims)

    assert len(pairs) == 6


# ---------------------------------------------------------------------------
# No self-pairs, no reversed duplicates
# ---------------------------------------------------------------------------

def test_no_self_pairs_generated():
    claims = _claims(4)

    pairs = _generate_pairs(claims)

    for a, b in pairs:
        assert a is not b


def test_no_reversed_duplicates_generated():
    claims = _claims(4)

    pairs = _generate_pairs(claims)

    index_by_id = {id(c): i for i, c in enumerate(claims)}
    for a, b in pairs:
        assert index_by_id[id(a)] < index_by_id[id(b)]

    seen = set()
    for a, b in pairs:
        key = (id(a), id(b))
        assert key not in seen
        seen.add(key)


# ---------------------------------------------------------------------------
# Pair limit
# ---------------------------------------------------------------------------

def test_pair_limit_under_boundary_passes():
    # C(10, 2) = 45, under max_pairs=50.
    claims = _claims(10)

    pairs = _generate_pairs(claims, max_pairs=50)

    assert len(pairs) == 45


def test_pair_limit_exceeded_raises():
    # C(11, 2) = 55, over max_pairs=50.
    claims = _claims(11)

    with pytest.raises(ValueError, match="exceeds max_pairs"):
        _generate_pairs(claims, max_pairs=50)


def test_pair_limit_custom_raises():
    # C(4, 2) = 6, over max_pairs=5.
    claims = _claims(4)

    with pytest.raises(ValueError, match="6"):
        _generate_pairs(claims, max_pairs=5)


def test_pair_limit_does_not_truncate():
    claims = _claims(11)

    with pytest.raises(ValueError):
        _generate_pairs(claims, max_pairs=50)


# ---------------------------------------------------------------------------
# Ordering preserved from input
# ---------------------------------------------------------------------------

def test_pair_order_preserved_from_input():
    a = _claim("first", document_id=1)
    b = _claim("second", document_id=2)
    c = _claim("third", document_id=3)

    pairs = _generate_pairs([a, b, c])

    assert pairs == [(a, b), (a, c), (b, c)]


def test_pair_order_with_different_input_permutation():
    a = _claim("first", document_id=1)
    b = _claim("second", document_id=2)
    c = _claim("third", document_id=3)

    pairs = _generate_pairs([c, a, b])

    assert pairs == [(c, a), (c, b), (a, b)]


# ---------------------------------------------------------------------------
# Helpers for _validate_pair_coverage tests
# ---------------------------------------------------------------------------

def _finding(pair_index: int, **overrides) -> _LLMContradictionFinding:
    base = {
        "pair_index": pair_index,
        "contradicts": True,
        "explanation": "Some explanation.",
        "confidence": 0.8,
    }
    base.update(overrides)
    return _LLMContradictionFinding.model_validate(base)


# ---------------------------------------------------------------------------
# Complete coverage (happy paths)
# ---------------------------------------------------------------------------

def test_coverage_complete_for_zero_pairs():
    # With no pairs, no findings should be required; passing [] is valid.
    _validate_pair_coverage([], 0)  # does not raise


def test_coverage_complete_for_one_pair():
    _validate_pair_coverage([_finding(0)], 1)  # does not raise


def test_coverage_complete_for_three_pairs():
    _validate_pair_coverage(
        [_finding(0), _finding(1), _finding(2)],
        3,
    )  # does not raise


def test_coverage_complete_in_any_order():
    # Order of findings should not matter; only coverage does.
    _validate_pair_coverage(
        [_finding(2), _finding(0), _finding(1)],
        3,
    )  # does not raise


# ---------------------------------------------------------------------------
# Missing pairs
# ---------------------------------------------------------------------------

def test_coverage_missing_one_pair_raises():
    # Expected 3, got 2.
    with pytest.raises(OllamaBadResponseError):
        _validate_pair_coverage(
            [_finding(0), _finding(1)],
            3,
        )


def test_coverage_no_findings_when_expected_raises():
    with pytest.raises(OllamaBadResponseError):
        _validate_pair_coverage([], 3)


# ---------------------------------------------------------------------------
# Duplicate pairs
# ---------------------------------------------------------------------------

def test_coverage_duplicate_index_raises():
    # Two findings for pair_index=0, missing pair_index=1.
    with pytest.raises(OllamaBadResponseError):
        _validate_pair_coverage(
            [_finding(0), _finding(0)],
            2,
        )


def test_coverage_duplicate_with_full_count_raises():
    # 3 findings, 3 expected, but one index duplicated (missing another).
    with pytest.raises(OllamaBadResponseError):
        _validate_pair_coverage(
            [_finding(0), _finding(0), _finding(1)],
            3,
        )


# ---------------------------------------------------------------------------
# Out-of-range indexes
# ---------------------------------------------------------------------------

def test_coverage_index_at_upper_bound_raises():
    # expected=3, valid indexes are 0, 1, 2; index 3 is out of range.
    with pytest.raises(OllamaBadResponseError):
        _validate_pair_coverage(
            [_finding(0), _finding(1), _finding(3)],
            3,
        )


def test_coverage_index_far_out_of_range_raises():
    with pytest.raises(OllamaBadResponseError):
        _validate_pair_coverage(
            [_finding(0), _finding(1), _finding(99)],
            3,
        )


# ---------------------------------------------------------------------------
# Safe error message
# ---------------------------------------------------------------------------

def test_coverage_error_message_is_generic():
    with pytest.raises(OllamaBadResponseError) as excinfo:
        _validate_pair_coverage([_finding(0), _finding(0)], 2)

    msg = str(excinfo.value)
    assert "invalid response" in msg.lower()
    # Should not leak the actual index values or counts in the client message.
    assert "duplicate" not in msg.lower()
    assert "pair_index" not in msg


# ---------------------------------------------------------------------------
# Diagnostic logging (details go to logs, not to the client)
# ---------------------------------------------------------------------------

def test_coverage_duplicate_is_logged(caplog):
    with caplog.at_level("WARNING", logger="app.services.contradiction_detection"):
        with pytest.raises(OllamaBadResponseError):
            _validate_pair_coverage([_finding(0), _finding(0)], 2)

    assert any("duplicate" in r.message.lower() for r in caplog.records)


def test_coverage_missing_is_logged(caplog):
    with caplog.at_level("WARNING", logger="app.services.contradiction_detection"):
        with pytest.raises(OllamaBadResponseError):
            _validate_pair_coverage([_finding(0)], 3)

    assert any("expected" in r.message.lower() for r in caplog.records)