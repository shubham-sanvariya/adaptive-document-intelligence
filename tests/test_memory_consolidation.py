import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError

from app.models.memory import Memory, MemoryType
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError
from app.services.memory_consolidation import (
    MemoryConsolidationDecision,
    MemoryConsolidationResponse,
    MemoryRelation,
    classify_memory_relationships,
)
from app.services.memory_persistence import create_memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_memory(
    db_session,
    *,
    content: str = "A memory.",
    memory_type: MemoryType = MemoryType.FACT,
) -> Memory:
    return create_memory(
        db_session,
        content=content,
        memory_type=memory_type,
        confidence=0.9,
    )


def _mock_chat_response(content: str) -> MagicMock:
    return MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={
            "message": {"role": "assistant", "content": content}
        }),
    )


def _response_json(*decisions: dict) -> str:
    return json.dumps({"decisions": list(decisions)})


def _decision_dict(candidate_index: int, relation: str = "duplicate", confidence: float = 0.9) -> dict:
    return {
        "candidate_index": candidate_index,
        "relation": relation,
        "confidence": confidence,
        "reasoning": "Some reasoning.",
    }


# ===========================================================================
# Schema tests
# ===========================================================================

def test_relation_enum_values():
    """The enum exposes exactly the five approved values."""
    assert set(r.value for r in MemoryRelation) == {
        "duplicate", "update", "complementary", "contradiction", "unrelated",
    }


def test_decision_valid():
    d = MemoryConsolidationDecision(
        candidate_index=0,
        relation=MemoryRelation.DUPLICATE,
        confidence=0.9,
        reasoning="Same fact.",
    )
    assert d.candidate_index == 0
    assert d.relation == MemoryRelation.DUPLICATE


def test_decision_rejects_negative_index():
    with pytest.raises(ValidationError):
        MemoryConsolidationDecision(
            candidate_index=-1,
            relation=MemoryRelation.DUPLICATE,
            confidence=0.9,
            reasoning="x",
        )


def test_decision_rejects_invalid_relation():
    with pytest.raises(ValidationError):
        MemoryConsolidationDecision(
            candidate_index=0,
            relation="not_a_relation",   # type: ignore[arg-type]
            confidence=0.9,
            reasoning="x",
        )


def test_decision_rejects_invalid_confidence():
    with pytest.raises(ValidationError):
        MemoryConsolidationDecision(
            candidate_index=0,
            relation=MemoryRelation.DUPLICATE,
            confidence=1.5,
            reasoning="x",
        )


def test_decision_rejects_empty_reasoning():
    with pytest.raises(ValidationError):
        MemoryConsolidationDecision(
            candidate_index=0,
            relation=MemoryRelation.DUPLICATE,
            confidence=0.9,
            reasoning="",
        )


def test_decision_strips_reasoning():
    d = MemoryConsolidationDecision(
        candidate_index=0,
        relation=MemoryRelation.DUPLICATE,
        confidence=0.9,
        reasoning="  spaces  ",
    )
    assert d.reasoning == "spaces"


def test_decision_rejects_extra_fields():
    with pytest.raises(ValidationError):
        MemoryConsolidationDecision.model_validate({
            "candidate_index": 0,
            "relation": "duplicate",
            "confidence": 0.9,
            "reasoning": "x",
            "extra": "rejected",
        })


# ===========================================================================
# Empty candidates — no LLM call
# ===========================================================================

def test_empty_candidates_returns_empty(db_session):
    """Empty candidate list -> [] without calling Ollama."""
    new_memory = _make_memory(db_session, content="New memory.")

    with patch(
        "app.services.memory_consolidation.httpx.post",
    ) as mock_post:
        result = classify_memory_relationships(new_memory, [])

    assert result == []
    mock_post.assert_not_called()


# ===========================================================================
# Happy paths
# ===========================================================================

def test_single_candidate_returns_single_decision(db_session):
    new_memory = _make_memory(db_session, content="PostgreSQL 17 is used.")
    candidate = _make_memory(db_session, content="PostgreSQL 15 is used.")

    response = _response_json(
        _decision_dict(candidate_index=0, relation="update", confidence=0.9),
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        decisions = classify_memory_relationships(new_memory, [candidate])

    assert len(decisions) == 1
    d = decisions[0]
    assert d.candidate_index == 0
    assert d.relation == MemoryRelation.UPDATE
    assert d.confidence == 0.9


def test_multiple_candidates_returns_one_decision_each(db_session):
    new_memory = _make_memory(db_session, content="PostgreSQL 17 is used.")
    candidates = [
        _make_memory(db_session, content="PostgreSQL 15 is used."),
        _make_memory(db_session, content="PostgreSQL stores user data."),
        _make_memory(db_session, content="Unrelated fact."),
    ]

    response = _response_json(
        _decision_dict(candidate_index=0, relation="update", confidence=0.9),
        _decision_dict(candidate_index=1, relation="complementary", confidence=0.8),
        _decision_dict(candidate_index=2, relation="unrelated", confidence=0.85),
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        decisions = classify_memory_relationships(new_memory, candidates)

    assert len(decisions) == 3
    assert decisions[0].relation == MemoryRelation.UPDATE
    assert decisions[1].relation == MemoryRelation.COMPLEMENTARY
    assert decisions[2].relation == MemoryRelation.UNRELATED


def test_all_relation_types_parsed(db_session):
    new_memory = _make_memory(db_session, content="New.")
    candidates = [
        _make_memory(db_session, content=f"C{i}.") for i in range(5)
    ]

    response = _response_json(
        _decision_dict(candidate_index=0, relation="duplicate"),
        _decision_dict(candidate_index=1, relation="update"),
        _decision_dict(candidate_index=2, relation="complementary"),
        _decision_dict(candidate_index=3, relation="contradiction"),
        _decision_dict(candidate_index=4, relation="unrelated"),
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        decisions = classify_memory_relationships(new_memory, candidates)

    relations = [d.relation for d in decisions]
    assert relations == [
        MemoryRelation.DUPLICATE,
        MemoryRelation.UPDATE,
        MemoryRelation.COMPLEMENTARY,
        MemoryRelation.CONTRADICTION,
        MemoryRelation.UNRELATED,
    ]


# ===========================================================================
# Coverage validation
# ===========================================================================

def test_missing_decision_raises(db_session):
    """Fewer decisions than candidates -> OllamaBadResponseError."""
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session, content=f"C{i}.") for i in range(3)]

    response = _response_json(
        _decision_dict(candidate_index=0),
        _decision_dict(candidate_index=1),
        # missing candidate_index=2
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


def test_extra_decision_raises(db_session):
    """More decisions than candidates -> OllamaBadResponseError."""
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session, content="C0.")]

    response = _response_json(
        _decision_dict(candidate_index=0),
        _decision_dict(candidate_index=1),   # extra
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


def test_out_of_range_index_raises(db_session):
    """candidate_index >= len(candidates) -> OllamaBadResponseError."""
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session, content="C0.")]

    response = _response_json(
        _decision_dict(candidate_index=5),
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


def test_duplicate_index_raises(db_session):
    """Two decisions with the same candidate_index -> OllamaBadResponseError."""
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session, content="C0."), _make_memory(db_session, content="C1.")]

    response = _response_json(
        _decision_dict(candidate_index=0),
        _decision_dict(candidate_index=0),   # duplicate, missing index=1
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


# ===========================================================================
# Schema violations
# ===========================================================================

def test_invalid_relation_from_llm_raises(db_session):
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session)]

    response = _response_json(
        {
            "candidate_index": 0,
            "relation": "same",   # invalid
            "confidence": 0.9,
            "reasoning": "x",
        }
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


def test_invalid_confidence_from_llm_raises(db_session):
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session)]

    response = _response_json(
        _decision_dict(candidate_index=0, confidence=1.5),
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


def test_empty_reasoning_from_llm_raises(db_session):
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session)]

    response = _response_json(
        {
            "candidate_index": 0,
            "relation": "duplicate",
            "confidence": 0.9,
            "reasoning": "",   # empty
        }
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


# ===========================================================================
# Malformed responses
# ===========================================================================

def test_malformed_json_raises(db_session):
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session)]

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response("not json"),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


def test_missing_decisions_key_raises(db_session):
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session)]

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response('{"other": []}'),
    ):
        with pytest.raises(OllamaBadResponseError):
            classify_memory_relationships(new_memory, candidates)


# ===========================================================================
# Transport failures
# ===========================================================================

def test_ollama_unavailable_raises(db_session):
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session)]

    with patch(
        "app.services.memory_consolidation.httpx.post",
        side_effect=httpx.ConnectError("refused"),
    ):
        with pytest.raises(OllamaUnavailableError):
            classify_memory_relationships(new_memory, candidates)


def test_http_error_raises_unavailable(db_session):
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session)]

    bad = MagicMock(spec=httpx.Response)
    bad.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500", request=httpx.Request("POST", "http://x"), response=bad,
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=bad,
    ):
        with pytest.raises(OllamaUnavailableError):
            classify_memory_relationships(new_memory, candidates)


# ===========================================================================
# Prompt content
# ===========================================================================

def test_prompt_includes_new_memory_and_candidates(db_session):
    new_memory = _make_memory(db_session, content="PostgreSQL 17.")
    candidates = [
        _make_memory(db_session, content="PostgreSQL 15."),
        _make_memory(db_session, content="Unrelated fact."),
    ]

    response = _response_json(
        _decision_dict(candidate_index=0),
        _decision_dict(candidate_index=1),
    )

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        classify_memory_relationships(new_memory, candidates)

    _, kwargs = mock_post.call_args
    user_content = kwargs["json"]["messages"][1]["content"]

    # New memory is present.
    assert "PostgreSQL 17." in user_content
    # Both candidates are present, with their indices.
    assert "PostgreSQL 15." in user_content
    assert "Unrelated fact." in user_content
    assert "[candidate_index=0]" in user_content
    assert "[candidate_index=1]" in user_content


def test_prompt_does_not_leak_source_identifiers(db_session):
    """Source IDs and user IDs are not shown to the LLM."""
    new_memory = _make_memory(db_session, content="New.")
    candidates = [_make_memory(db_session, content="Old.")]

    response = _response_json(_decision_dict(candidate_index=0))

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        classify_memory_relationships(new_memory, candidates)

    _, kwargs = mock_post.call_args
    user_content = kwargs["json"]["messages"][1]["content"]

    # No internal identifiers.
    assert "document_id" not in user_content
    assert "chunk_index" not in user_content
    assert "user_id" not in user_content


def test_prompt_defines_all_five_relations(db_session):
    """The system prompt names all five relation types."""
    from app.services.memory_consolidation import _CONSOLIDATION_PROMPT

    lowered = " ".join(_CONSOLIDATION_PROMPT.lower().split())
    for relation in ["duplicate", "update", "complementary", "contradiction", "unrelated"]:
        assert relation in lowered


def test_prompt_distinguishes_update_from_duplicate(db_session):
    """The prompt explicitly notes version changes are UPDATEs."""
    from app.services.memory_consolidation import _CONSOLIDATION_PROMPT

    lowered = " ".join(_CONSOLIDATION_PROMPT.lower().split())
    # Must explicitly address version changes.
    assert "version" in lowered
    # And must not confuse UPDATE with DUPLICATE.
    assert "update" in lowered and "duplicate" in lowered


# ===========================================================================
# Model parameter forwarding
# ===========================================================================

def test_custom_model_forwarded(db_session):
    new_memory = _make_memory(db_session)
    candidates = [_make_memory(db_session)]

    response = _response_json(_decision_dict(candidate_index=0))

    with patch(
        "app.services.memory_consolidation.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        classify_memory_relationships(new_memory, candidates, model="custom-llm:v1")

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == "custom-llm:v1"