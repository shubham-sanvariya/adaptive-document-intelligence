import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from app.core.config import settings

from app.models.memory import MemoryType
from app.services.claims import ExtractedClaim
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError
from app.services.memory_extraction import (
    extract_memory_candidates,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _claim(text: str = "Fact.", document_id: int = 1, chunk_index: int = 0) -> ExtractedClaim:
    return ExtractedClaim(
        claim_text=text,
        document_id=document_id,
        chunk_index=chunk_index,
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


def _response_json(*candidates: dict) -> str:
    return json.dumps({"memories": list(candidates)})


# ---------------------------------------------------------------------------
# Empty input — no LLM call
# ---------------------------------------------------------------------------

def test_empty_claims_returns_empty_without_llm_call():
    with patch(
        "app.services.memory_extraction.httpx.post",
    ) as mock_post:
        result = extract_memory_candidates([])

    assert result == []
    mock_post.assert_not_called()


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------

def test_single_memory_candidate():
    claims = [_claim("The project uses PostgreSQL.")]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "fact",
        "content": "The project uses PostgreSQL.",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        candidates = extract_memory_candidates(claims)

    assert len(candidates) == 1
    c = candidates[0]
    assert c.claim_index == 0
    assert c.memory_type == MemoryType.FACT
    assert c.content == "The project uses PostgreSQL."
    assert c.confidence == 0.9


def test_multiple_memory_candidates():
    claims = [
        _claim("The project uses PostgreSQL."),
        _claim("It rained today."),   # not worth remembering
        _claim("User prefers concise answers."),
    ]

    response = _response_json(
        {"claim_index": 0, "memory_type": "fact", "content": "Uses PostgreSQL.", "confidence": 0.9},
        {"claim_index": 2, "memory_type": "preference", "content": "Prefers concise answers.", "confidence": 0.8},
    )

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        candidates = extract_memory_candidates(claims)

    assert len(candidates) == 2
    assert candidates[0].claim_index == 0
    assert candidates[1].claim_index == 2
    assert candidates[1].memory_type == MemoryType.PREFERENCE


def test_empty_selection_returns_empty():
    claims = [_claim("Not worth remembering.")]

    response = _response_json()   # {"memories": []}

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        candidates = extract_memory_candidates(claims)

    assert candidates == []


def test_confidence_optional():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "summary",
        "content": "A summary.",
        # no confidence
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        candidates = extract_memory_candidates(claims)

    assert len(candidates) == 1
    assert candidates[0].confidence is None


# ---------------------------------------------------------------------------
# Index / duplicate validation
# ---------------------------------------------------------------------------

def test_claim_index_out_of_range_raises():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 5,
        "memory_type": "fact",
        "content": "x",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_duplicate_claim_index_raises():
    claims = [_claim("A."), _claim("B.")]

    response = _response_json(
        {"claim_index": 0, "memory_type": "fact", "content": "x", "confidence": 0.9},
        {"claim_index": 0, "memory_type": "preference", "content": "y", "confidence": 0.9},
    )

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


# ---------------------------------------------------------------------------
# Schema violations
# ---------------------------------------------------------------------------

def test_invalid_memory_type_raises():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "opinion",   # not a MemoryType
        "content": "x",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_empty_content_raises():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "fact",
        "content": "",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_invalid_confidence_raises():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "fact",
        "content": "x",
        "confidence": 1.5,   # > 1.0
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_extra_field_raises():
    claims = [_claim()]

    response = json.dumps({
        "memories": [{
            "claim_index": 0,
            "memory_type": "fact",
            "content": "x",
            "confidence": 0.9,
            "extra_field": "rejected",
        }]
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


# ---------------------------------------------------------------------------
# Malformed responses
# ---------------------------------------------------------------------------

def test_malformed_json_raises():
    claims = [_claim()]

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response("not json at all"),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_missing_memories_key_raises():
    claims = [_claim()]

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response('{"other": "shape"}'),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


# ---------------------------------------------------------------------------
# Transport failures
# ---------------------------------------------------------------------------

def test_ollama_unavailable_raises():
    claims = [_claim()]

    with patch(
        "app.services.memory_extraction.httpx.post",
        side_effect=httpx.ConnectError("refused"),
    ):
        with pytest.raises(OllamaUnavailableError):
            extract_memory_candidates(claims)


def test_http_error_raises_unavailable():
    claims = [_claim()]

    bad = MagicMock(spec=httpx.Response)
    bad.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500", request=httpx.Request("POST", "http://x"), response=bad,
    )

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=bad,
    ):
        with pytest.raises(OllamaUnavailableError):
            extract_memory_candidates(claims)


# ---------------------------------------------------------------------------
# Prompt content — verify the LLM was given the right instruction
# ---------------------------------------------------------------------------

def test_prompt_includes_claim_indexes_and_text():
    claims = [
        _claim("First claim."),
        _claim("Second claim."),
    ]

    response = _response_json()   # empty selection
    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims)

    # Inspect the messages payload.
    _, kwargs = mock_post.call_args
    messages = kwargs["json"]["messages"]
    user_content = messages[1]["content"]
    assert "[claim_index=0] First claim." in user_content
    assert "[claim_index=1] Second claim." in user_content


def test_prompt_does_not_leak_source_identifiers():
    claims = [_claim("A claim.", document_id=42, chunk_index=7)]

    response = _response_json()
    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims)

    _, kwargs = mock_post.call_args
    user_content = kwargs["json"]["messages"][1]["content"]
    assert "document_id" not in user_content
    assert "chunk_index" not in user_content
    assert "42" not in user_content
    assert "7" not in user_content


def test_prompt_requests_json_format():
    claims = [_claim()]

    response = _response_json()
    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims)

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["format"] == "json"
    assert kwargs["json"]["stream"] is False

def test_model_parameter_forwarded_to_payload():
    """When a model is explicitly passed, it must appear in the Ollama payload."""
    claims = [_claim()]
    response = _response_json()

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims, model="custom-model:latest")

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == "custom-model:latest"


def test_model_defaults_to_settings_when_not_provided():
    """When no model is passed, settings.GENERATION_MODEL is used."""
    from app.core.config import settings
    claims = [_claim()]
    response = _response_json()

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims)

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == settings.GENERATION_MODEL


def test_invalid_claim_type_rejected():
    """Passing non-ExtractedClaim items raises ValueError with a clear message."""
    with pytest.raises(ValueError, match="must be ExtractedClaim"):
        extract_memory_candidates(["not a claim"])   # type: ignore[list-item]


def test_invalid_claim_type_second_item_rejected():
    """The error message identifies which item is invalid."""
    claims = [_claim("Valid."), "invalid"]   # type: ignore[list-item]
    with pytest.raises(ValueError, match="claims\\[1\\]"):
        extract_memory_candidates(claims)


def test_whitespace_only_content_raises():
    """Whitespace-only content is rejected (not just empty string)."""
    claims = [_claim()]
    response = _response_json({
        "claim_index": 0,
        "memory_type": "fact",
        "content": "   \n\t ",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_prompt_enforces_single_claim_per_memory():
    """The prompt must explicitly require one source claim per memory."""
    from app.services.memory_extraction import _MEMORY_EXTRACTION_PROMPT

    lowered = " ".join(_MEMORY_EXTRACTION_PROMPT.lower().split())
    assert "exactly one" in lowered
    assert "do not combine" in lowered