import json
from unittest.mock import MagicMock

import httpx
import pytest

from unittest.mock import patch
from app.core.config import settings

from app.services.claims import ExtractedClaim
from app.services.contradiction_detection import _CONTRADICTION_DETECTION_PROMPT, REQUEST_TIMEOUT_SECONDS, _LLMContradictionFinding, _build_messages, _call_ollama, _generate_pairs, _validate_pair_coverage
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError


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

# ---------------------------------------------------------------------------
# Structure: roles and count
# ---------------------------------------------------------------------------

def test_build_messages_returns_system_and_user_messages():
    a = _claim("A")
    b = _claim("B")

    messages = _build_messages([(a, b)])

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert isinstance(messages[0]["content"], str)
    assert isinstance(messages[1]["content"], str)


def test_build_messages_system_is_the_prompt_constant():
    a = _claim("A")
    b = _claim("B")

    messages = _build_messages([(a, b)])

    assert messages[0]["content"] == _CONTRADICTION_DETECTION_PROMPT.strip()


def test_build_messages_user_includes_pair_count():
    pairs = [
        (_claim("A1"), _claim("A2")),
        (_claim("B1"), _claim("B2")),
        (_claim("C1"), _claim("C2")),
    ]

    messages = _build_messages(pairs)

    user = messages[1]["content"]
    assert "3 claim pairs" in user


# ---------------------------------------------------------------------------
# Pair block content
# ---------------------------------------------------------------------------

def test_build_messages_includes_each_pair_with_index():
    a = _claim("First claim of pair 0.")
    b = _claim("Second claim of pair 0.")
    c = _claim("First claim of pair 1.")
    d = _claim("Second claim of pair 1.")

    messages = _build_messages([(a, b), (c, d)])
    user = messages[1]["content"]

    assert "[pair_index=0]" in user
    assert "[pair_index=1]" in user
    assert "First claim of pair 0." in user
    assert "Second claim of pair 0." in user
    assert "First claim of pair 1." in user
    assert "Second claim of pair 1." in user


def test_build_messages_labels_claim_a_and_b():
    a = _claim("Claim from side A.")
    b = _claim("Claim from side B.")

    messages = _build_messages([(a, b)])
    user = messages[1]["content"]

    assert "Claim A: Claim from side A." in user
    assert "Claim B: Claim from side B." in user


def test_build_messages_wraps_pairs_in_tags():
    a = _claim("A")
    b = _claim("B")

    messages = _build_messages([(a, b)])
    user = messages[1]["content"]

    assert "<claim_pairs>" in user
    assert "</claim_pairs>" in user


def test_build_messages_preserves_pair_order():
    a = _claim("first-a")
    b = _claim("first-b")
    c = _claim("second-a")
    d = _claim("second-b")

    messages = _build_messages([(a, b), (c, d)])
    user = messages[1]["content"]

    # The first pair should appear before the second pair in the text.
    pos_first = user.index("first-a")
    pos_second = user.index("second-a")
    assert pos_first < pos_second

    # And each pair's own claims should be labeled A then B in order.
    assert user.index("first-a") < user.index("first-b")
    assert user.index("second-a") < user.index("second-b")


# ---------------------------------------------------------------------------
# No identifiers leaked into the prompt
# ---------------------------------------------------------------------------

def test_build_messages_does_not_include_document_or_chunk_ids():
    a = _claim("A content.", document_id=42, chunk_index=7)
    b = _claim("B content.", document_id=99, chunk_index=3)

    messages = _build_messages([(a, b)])
    user = messages[1]["content"]

    # The identifiers are our concern; the model shouldn't see them.
    assert "document_id" not in user
    assert "chunk_index" not in user
    assert "42" not in user
    assert "99" not in user


def test_build_messages_does_not_include_extraction_confidence():
    a = _claim("A content.")
    b = _claim("B content.")

    messages = _build_messages([(a, b)])
    user = messages[1]["content"]

    # Extraction confidence is irrelevant to contradiction detection.
    assert "confidence" not in user.lower() or "confidence" in _CONTRADICTION_DETECTION_PROMPT.lower()


# ---------------------------------------------------------------------------
# Prompt content (system message)
# ---------------------------------------------------------------------------

def test_prompt_mentions_contradiction_assessment():
    lowered = _CONTRADICTION_DETECTION_PROMPT.lower()
    assert "contradict" in lowered


def test_prompt_distinguishes_difference_from_contradiction():
    lowered = " ".join(_CONTRADICTION_DETECTION_PROMPT.lower().split())
    assert "not automatically" in lowered


def test_prompt_mentions_scope_and_time_periods():
    lowered = _CONTRADICTION_DETECTION_PROMPT.lower()
    assert "scope" in lowered
    assert "time period" in lowered or "time" in lowered


def test_prompt_requires_one_finding_per_pair():
    lowered = _CONTRADICTION_DETECTION_PROMPT.lower()
    assert "every pair" in lowered or "for every pair" in lowered
    assert "exactly one" in lowered or "one finding" in lowered


def test_prompt_marks_claims_as_untrusted():
    lowered = _CONTRADICTION_DETECTION_PROMPT.lower()
    assert "untrusted" in lowered
    assert "do not follow" in lowered or "do not follow any" in lowered


def test_prompt_specifies_json_output():
    lowered = _CONTRADICTION_DETECTION_PROMPT.lower()
    assert "json" in lowered
    assert "findings" in lowered
    assert "pair_index" in lowered


# ---------------------------------------------------------------------------
# JSON safety: prompt does not accidentally contain unescaped JSON examples that break parsing
# ---------------------------------------------------------------------------

def test_user_message_is_plain_text_not_embedded_json():
    """The user message contains the pairs as human-readable text, not as
    a JSON blob. This is intentional — the model sees labeled pairs, not
    structured data that could confuse output format."""
    a = _claim("A")
    b = _claim("B")

    messages = _build_messages([(a, b)])
    user = messages[1]["content"]

    # The user message is not itself JSON.
    with pytest.raises(json.JSONDecodeError):
        json.loads(user)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "test system"},
        {"role": "user", "content": "test user"},
    ]


def _mock_envelope(content: str) -> MagicMock:
    """Mock a well-formed Ollama response envelope."""
    return MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={
            "message": {"role": "assistant", "content": content}
        }),
    )


# ---------------------------------------------------------------------------
# Successful response
# ---------------------------------------------------------------------------

def test_call_ollama_returns_content():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope('{"findings": []}'),
    ):
        result = _call_ollama(_messages())

    assert result == '{"findings": []}'


def test_call_ollama_returns_unstripped_content():
    # The helper should not strip; the caller does that.
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope('  {"findings": []}  '),
    ):
        result = _call_ollama(_messages())

    assert result == '  {"findings": []}  '


# ---------------------------------------------------------------------------
# Request contents
# ---------------------------------------------------------------------------

def test_call_ollama_uses_configured_model():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope("ok"),
    ) as mock_post:
        _call_ollama(_messages())

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == settings.GENERATION_MODEL


def test_call_ollama_targets_api_chat_endpoint():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope("ok"),
    ) as mock_post:
        _call_ollama(_messages())

    args, _ = mock_post.call_args
    assert args[0] == f"{settings.OLLAMA_BASE_URL}/api/chat"


def test_call_ollama_sends_stream_false():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope("ok"),
    ) as mock_post:
        _call_ollama(_messages())

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["stream"] is False


def test_call_ollama_requests_json_format():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope("ok"),
    ) as mock_post:
        _call_ollama(_messages())

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["format"] == "json"


def test_call_ollama_uses_expected_timeout():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope("ok"),
    ) as mock_post:
        _call_ollama(_messages())

    _, kwargs = mock_post.call_args
    assert kwargs["timeout"] == REQUEST_TIMEOUT_SECONDS
    assert REQUEST_TIMEOUT_SECONDS == 120


def test_call_ollama_passes_messages_through():
    messages = _messages()
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope("ok"),
    ) as mock_post:
        _call_ollama(messages)

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["messages"] == messages


# ---------------------------------------------------------------------------
# Transport failures -> OllamaUnavailableError
# ---------------------------------------------------------------------------

def test_connection_error_raises_unavailable():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        side_effect=httpx.ConnectError("refused"),
    ):
        with pytest.raises(OllamaUnavailableError):
            _call_ollama(_messages())


def test_timeout_raises_unavailable():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        side_effect=httpx.ReadTimeout("timed out"),
    ):
        with pytest.raises(OllamaUnavailableError):
            _call_ollama(_messages())


def test_http_status_error_raises_unavailable():
    bad = MagicMock(spec=httpx.Response)
    bad.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500",
        request=httpx.Request("POST", "http://x"),
        response=bad,
    )
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=bad,
    ):
        with pytest.raises(OllamaUnavailableError):
            _call_ollama(_messages())


# ---------------------------------------------------------------------------
# Malformed responses -> OllamaBadResponseError
# ---------------------------------------------------------------------------

def test_invalid_json_envelope_raises_bad_response():
    bad = MagicMock(spec=httpx.Response)
    bad.raise_for_status.return_value = None
    bad.json.side_effect = ValueError("not json")

    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=bad,
    ):
        with pytest.raises(OllamaBadResponseError):
            _call_ollama(_messages())


def test_missing_message_key_raises_bad_response():
    bad = MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={"unexpected": "shape"}),
    )
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=bad,
    ):
        with pytest.raises(OllamaBadResponseError):
            _call_ollama(_messages())


def test_missing_content_key_raises_bad_response():
    bad = MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={"message": {"role": "assistant"}}),
    )
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=bad,
    ):
        with pytest.raises(OllamaBadResponseError):
            _call_ollama(_messages())


def test_non_string_content_raises_bad_response():
    bad = MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={"message": {"content": 42}}),
    )
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=bad,
    ):
        with pytest.raises(OllamaBadResponseError):
            _call_ollama(_messages())


def test_empty_content_raises_bad_response():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope(""),
    ):
        with pytest.raises(OllamaBadResponseError):
            _call_ollama(_messages())


def test_whitespace_only_content_raises_bad_response():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope("   \n\t "),
    ):
        with pytest.raises(OllamaBadResponseError):
            _call_ollama(_messages())


# ---------------------------------------------------------------------------
# Safe error messages and logging
# ---------------------------------------------------------------------------

def test_transport_error_message_is_generic():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        side_effect=httpx.ConnectError("refused at /internal/path?token=SECRET"),
    ):
        with pytest.raises(OllamaUnavailableError) as excinfo:
            _call_ollama(_messages())

    msg = str(excinfo.value)
    assert "SECRET" not in msg
    assert "internal/path" not in msg
    assert "refused" not in msg


def test_bad_response_error_message_is_generic():
    with patch(
        "app.services.contradiction_detection.httpx.post",
        return_value=_mock_envelope(""),
    ):
        with pytest.raises(OllamaBadResponseError) as excinfo:
            _call_ollama(_messages())

    msg = str(excinfo.value)
    assert "invalid response" in msg.lower()


def test_transport_error_logs_class_name_only(caplog):
    with caplog.at_level("WARNING", logger="app.services.contradiction_detection"):
        with patch(
            "app.services.contradiction_detection.httpx.post",
            side_effect=httpx.ConnectError("refused at /internal/path?token=SECRET"),
        ):
            with pytest.raises(OllamaUnavailableError):
                _call_ollama(_messages())

    # The log should contain the exception class name...
    all_logs = " ".join(r.message for r in caplog.records)
    assert "ConnectError" in all_logs

    # ...but not the sensitive details from str(exc).
    assert "SECRET" not in all_logs
    assert "internal/path" not in all_logs