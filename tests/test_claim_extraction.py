import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.services.claim_extraction import extract_claims
from app.services.claims import ExtractedClaim
from app.services.errors import (
    OllamaBadResponseError,
    OllamaUnavailableError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_chat_response(content: str) -> MagicMock:
    """Mock the Ollama envelope — content is the model's JSON string."""
    return MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={
            "message": {"role": "assistant", "content": content}
        }),
    )


def _claims_content(*items: dict) -> str:
    """Serialize a `claims` payload to what the model would return."""
    return json.dumps({"claims": list(items)})


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------

def test_extract_single_claim():
    content = _claims_content(
        {"claim": "Employees receive 20 days of annual leave.", "confidence": 0.9}
    )
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        claims = extract_claims(
            text="Employees receive 20 days of annual leave.",
            document_id=5,
            chunk_index=2,
        )

    assert len(claims) == 1
    c = claims[0]
    assert c.claim_text == "Employees receive 20 days of annual leave."
    assert c.document_id == 5
    assert c.chunk_index == 2
    assert c.confidence == 0.9


def test_extract_multiple_claims():
    content = _claims_content(
        {"claim": "Employees receive 20 days of annual leave.", "confidence": 0.9},
        {"claim": "Unused leave may be carried forward for up to 5 days.", "confidence": 0.85},
    )
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        claims = extract_claims("...", document_id=3, chunk_index=1)

    assert len(claims) == 2
    assert claims[0].claim_text.startswith("Employees")
    assert claims[1].claim_text.startswith("Unused")
    assert all(c.document_id == 3 for c in claims)
    assert all(c.chunk_index == 1 for c in claims)


def test_extract_empty_claims_list():
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response('{"claims": []}'),
    ):
        claims = extract_claims("No factual content here.", document_id=1, chunk_index=0)

    assert claims == []


def test_confidence_can_be_missing():
    content = _claims_content({"claim": "Some fact."})
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        claims = extract_claims("Some fact.", document_id=1, chunk_index=0)

    assert len(claims) == 1
    assert claims[0].confidence is None


def test_markdown_fenced_json_is_handled():
    inner = _claims_content({"claim": "Fact.", "confidence": 0.8})
    fenced = f"```json\n{inner}\n```"
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(fenced),
    ):
        claims = extract_claims("Fact.", document_id=1, chunk_index=0)

    assert len(claims) == 1
    assert claims[0].claim_text == "Fact."


# ---------------------------------------------------------------------------
# Identifier provenance
# ---------------------------------------------------------------------------

def test_identifiers_come_from_caller_arguments():
    """When the model produces only claim+confidence, caller IDs are attached."""
    content = _claims_content({"claim": "Fact.", "confidence": 0.9})
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        claims = extract_claims("Fact.", document_id=7, chunk_index=3)

    assert len(claims) == 1
    assert claims[0].document_id == 7
    assert claims[0].chunk_index == 3


def test_extra_fields_in_model_output_rejected():
    """extra='forbid' on the LLM schema rejects any field besides claim/confidence."""
    content = json.dumps({
        "claims": [{
            "claim": "Fact.",
            "confidence": 0.9,
            "document_id": 999,
            "chunk_index": 99,
        }]
    })
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_claims("Fact.", document_id=7, chunk_index=3)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_empty_text_raises_value_error():
    with pytest.raises(ValueError):
        extract_claims("", document_id=1, chunk_index=0)


def test_whitespace_only_text_raises_value_error():
    with pytest.raises(ValueError):
        extract_claims("   \n\t ", document_id=1, chunk_index=0)


# ---------------------------------------------------------------------------
# Transport failures
# ---------------------------------------------------------------------------

def test_connection_error_raises_ollama_unavailable():
    with patch(
        "app.services.claim_extraction.httpx.post",
        side_effect=httpx.ConnectError("refused"),
    ):
        with pytest.raises(OllamaUnavailableError, match="claim extraction"):
            extract_claims("text", document_id=1, chunk_index=0)


def test_http_error_raises_ollama_unavailable():
    bad = MagicMock(spec=httpx.Response)
    bad.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500", request=httpx.Request("POST", "http://x"), response=bad,
    )
    with patch("app.services.claim_extraction.httpx.post", return_value=bad):
        with pytest.raises(OllamaUnavailableError):
            extract_claims("text", document_id=1, chunk_index=0)


# ---------------------------------------------------------------------------
# Malformed responses — safe generic message
# ---------------------------------------------------------------------------

def test_unexpected_envelope_shape_raises_bad_response():
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=MagicMock(
            spec=httpx.Response,
            raise_for_status=MagicMock(return_value=None),
            json=MagicMock(return_value={"unexpected": "shape"}),
        ),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims("text", document_id=1, chunk_index=0)

    msg = str(excinfo.value).lower()
    assert "invalid response" in msg
    assert "unexpected" not in msg
    assert "shape" not in msg


def test_non_json_content_raises_bad_response():
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response("not JSON at all"),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims("text", document_id=1, chunk_index=0)

    msg = str(excinfo.value)
    assert "invalid response" in msg.lower()
    # The raw content must not leak into the exception message.
    assert "not JSON at all" not in msg


def test_missing_claims_key_raises_bad_response():
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response('{"other": "stuff"}'),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims("text", document_id=1, chunk_index=0)

    msg = str(excinfo.value)
    assert "invalid response" in msg.lower()
    assert "other" not in msg
    assert "stuff" not in msg


def test_claims_not_a_list_raises_bad_response():
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response('{"claims": "not a list"}'),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims("text", document_id=1, chunk_index=0)

    msg = str(excinfo.value)
    assert "invalid response" in msg.lower()
    assert "not a list" not in msg


def test_claim_item_missing_field_raises_bad_response():
    content = json.dumps({"claims": [{"confidence": 0.9}]})  # no "claim"
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims("text", document_id=1, chunk_index=0)

    msg = str(excinfo.value)
    assert "invalid response" in msg.lower()
    assert "confidence" not in msg


def test_claim_null_raises_bad_response():
    content = json.dumps({"claims": [{"claim": None, "confidence": 0.9}]})
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims("text", document_id=1, chunk_index=0)

    msg = str(excinfo.value)
    assert "invalid response" in msg.lower()
    assert "None" not in msg


def test_claim_empty_string_raises_bad_response():
    content = json.dumps({"claims": [{"claim": "", "confidence": 0.9}]})
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_claims("text", document_id=1, chunk_index=0)


def test_invalid_claim_fails_extracted_claim_validation():
    # confidence out of range → _LLMClaim rejects before ExtractedClaim even runs
    content = json.dumps({"claims": [{"claim": "x", "confidence": 1.5}]})
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims("text", document_id=1, chunk_index=0)

    msg = str(excinfo.value)
    assert "invalid response" in msg.lower()
    assert "1.5" not in msg


# ---------------------------------------------------------------------------
# Unexpected fields (strict schema)
# ---------------------------------------------------------------------------

def test_unexpected_top_level_field_rejected():
    content = json.dumps({
        "claims": [],
        "unexpected_field": True,
    })
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_claims("text", document_id=1, chunk_index=0)


def test_unexpected_item_field_rejected():
    content = json.dumps({
        "claims": [{"claim": "x", "confidence": 0.9, "extra": "field"}],
    })
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_claims("text", document_id=1, chunk_index=0)


# ---------------------------------------------------------------------------
# Error-message confidentiality
# ---------------------------------------------------------------------------

def test_error_messages_do_not_include_raw_content():
    """The client-facing error must not contain the document or model output."""
    content = json.dumps({"claims": [{"claim": None}]})
    marker = "SENSITIVE_DOCUMENT_TEXT_MARKER"

    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims(marker, document_id=1, chunk_index=0)

    assert marker not in str(excinfo.value)
    assert content not in str(excinfo.value)


def test_error_message_does_not_include_raw_json_content():
    content = "SENSITIVE_MODEL_OUTPUT_MARKER not json"
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            extract_claims("text", document_id=1, chunk_index=0)

    assert "SENSITIVE_MODEL_OUTPUT_MARKER" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# Diagnostic logs (detail relocated, not deleted)
# ---------------------------------------------------------------------------

def test_validation_details_are_logged(caplog):
    """The specific cause must be in the log, not in the exception."""
    content = json.dumps({"claims": [{"claim": None}]})
    with patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response(content),
    ):
        with caplog.at_level("WARNING", logger="app.services.claim_extraction"):
            with pytest.raises(OllamaBadResponseError):
                extract_claims("text", document_id=1, chunk_index=0)

    assert any(
        "failed schema validation" in r.message.lower()
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# Unexpected bugs propagate (not swallowed by a broad except)
# ---------------------------------------------------------------------------

def test_unexpected_python_bug_is_not_swallowed():
    """A real bug must propagate, not be masked as OllamaBadResponseError."""
    with patch(
        "app.services.claim_extraction._LLMClaimResponse.model_validate",
        side_effect=AttributeError("simulated bug"),
    ), patch(
        "app.services.claim_extraction.httpx.post",
        return_value=_mock_chat_response('{"claims": []}'),
    ):
        with pytest.raises(AttributeError):
            extract_claims("text", document_id=1, chunk_index=0)


# ---------------------------------------------------------------------------
# Prompt content
# ---------------------------------------------------------------------------

def test_prompt_instructs_json_only_and_no_identifiers():
    from app.services.claim_extraction import _CLAIM_EXTRACTION_PROMPT

    lowered = _CLAIM_EXTRACTION_PROMPT.lower()
    assert "json" in lowered
    assert "document id" in lowered or "document_id" in lowered
    assert "do not include" in lowered or "automatically" in lowered


def test_prompt_marks_excerpt_as_untrusted():
    from app.services.claim_extraction import _CLAIM_EXTRACTION_PROMPT

    lowered = _CLAIM_EXTRACTION_PROMPT.lower()
    assert "untrusted" in lowered
    assert "do not follow" in lowered or "ignore" in lowered


def test_prompt_uses_excerpt_tags():
    from app.services.claim_extraction import _build_messages

    messages = _build_messages("some document text")
    user_content = messages[1]["content"]
    assert "<excerpt>" in user_content
    assert "</excerpt>" in user_content
    assert "some document text" in user_content