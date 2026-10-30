import pytest
from pydantic import ValidationError

from app.services.contradiction_detection import (
    _LLMContradictionFinding,
    _LLMContradictionResponse,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _finding(**overrides) -> dict:
    base = {
        "pair_index": 0,
        "contradicts": True,
        "explanation": "Different leave allowances.",
        "confidence": 0.8,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. Valid finding
# ---------------------------------------------------------------------------

def test_valid_finding_accepted():
    f = _LLMContradictionFinding(**_finding())

    assert f.pair_index == 0
    assert f.contradicts is True
    assert f.explanation == "Different leave allowances."
    assert f.confidence == 0.8


def test_valid_finding_for_non_contradiction():
    f = _LLMContradictionFinding(**_finding(
        contradicts=False,
        explanation="Different policy periods; both may be true.",
        confidence=0.85,
    ))

    assert f.contradicts is False


def test_explanation_is_stripped():
    f = _LLMContradictionFinding(**_finding(explanation="  surrounded  "))
    assert f.explanation == "surrounded"


# ---------------------------------------------------------------------------
# 2. Confidence boundaries
# ---------------------------------------------------------------------------

def test_confidence_below_zero_rejected():
    with pytest.raises(ValidationError):
        _LLMContradictionFinding(**_finding(confidence=-0.01))


def test_confidence_above_one_rejected():
    with pytest.raises(ValidationError):
        _LLMContradictionFinding(**_finding(confidence=1.01))


def test_confidence_boundaries_accepted():
    _LLMContradictionFinding(**_finding(confidence=0.0))
    _LLMContradictionFinding(**_finding(confidence=1.0))


# ---------------------------------------------------------------------------
# 3. Explanation validation
# ---------------------------------------------------------------------------

def test_empty_explanation_rejected():
    with pytest.raises(ValidationError):
        _LLMContradictionFinding(**_finding(explanation=""))


def test_whitespace_only_explanation_rejected():
    with pytest.raises(ValidationError):
        _LLMContradictionFinding(**_finding(explanation="   \n\t "))


# ---------------------------------------------------------------------------
# 4. Pair index validation
# ---------------------------------------------------------------------------

def test_negative_pair_index_rejected():
    with pytest.raises(ValidationError):
        _LLMContradictionFinding(**_finding(pair_index=-1))


def test_zero_pair_index_accepted():
    f = _LLMContradictionFinding(**_finding(pair_index=0))
    assert f.pair_index == 0


# ---------------------------------------------------------------------------
# 5. Unexpected fields
# ---------------------------------------------------------------------------

def test_unexpected_finding_field_rejected():
    with pytest.raises(ValidationError):
        _LLMContradictionFinding(**_finding(severity="high"))


def test_unexpected_response_field_rejected():
    with pytest.raises(ValidationError):
        _LLMContradictionResponse.model_validate({
            "findings": [_finding()],
            "extra_field": True,
        })

def test_response_accepts_empty_findings_list():
    r = _LLMContradictionResponse(findings=[])
    assert r.findings == []


def test_response_accepts_valid_findings_list():
    r = _LLMContradictionResponse(
        findings=[
            _LLMContradictionFinding(**_finding(pair_index=0)),
            _LLMContradictionFinding(**_finding(pair_index=1)),
        ]
    )

    assert len(r.findings) == 2
    assert [f.pair_index for f in r.findings] == [0, 1]


def test_response_rejects_invalid_item():
    # A finding with a bad confidence fails at the list level.
    with pytest.raises(ValidationError):
        _LLMContradictionResponse(
            findings=[
                _LLMContradictionFinding(**_finding()),
                _LLMContradictionFinding(**_finding(confidence=2.0)),
            ],
        )