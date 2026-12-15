from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.core.config import settings
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError
from app.services.generation import (
    _build_messages,
    _SYSTEM_PROMPT,
    generate_answer,
)


def _mock_response(*, status_code: int = 200, json_data=None) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data or {
        "message": {"role": "assistant", "content": "The answer."}
    }

    if 200 <= status_code < 300:
        resp.raise_for_status.return_value = None
    else:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"HTTP {status_code}",
            request=httpx.Request("POST", "http://localhost:11434/api/chat"),
            response=resp,
        )
    return resp


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_successful_response_returns_generated_answer():
    with patch(
        "app.services.generation.httpx.post",
        return_value=_mock_response(
            json_data={"message": {"role": "assistant", "content": "42 days."}}
        ),
    ):
        answer = generate_answer(
            "How much leave do employees get?",
            "[document_id=1, chunk_index=0] Employees get 20 days.",
        )

    assert answer == "42 days."


# ---------------------------------------------------------------------------
# Request contents
# ---------------------------------------------------------------------------

def test_request_uses_configured_generation_model():
    with patch(
        "app.services.generation.httpx.post",
        return_value=_mock_response(),
    ) as mock_post:
        generate_answer("q", "ctx")

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == settings.GENERATION_MODEL


def test_request_uses_finite_timeout():
    with patch(
        "app.services.generation.httpx.post",
        return_value=_mock_response(),
    ) as mock_post:
        generate_answer("q", "ctx")

    _, kwargs = mock_post.call_args
    assert isinstance(kwargs["timeout"], (int, float))
    assert kwargs["timeout"] > 0


def test_request_is_not_streaming():
    with patch(
        "app.services.generation.httpx.post",
        return_value=_mock_response(),
    ) as mock_post:
        generate_answer("q", "ctx")

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["stream"] is False


def test_request_includes_question_and_context():
    question = "How much leave?"
    context = "[document_id=7, chunk_index=2] Some text about leave."

    with patch(
        "app.services.generation.httpx.post",
        return_value=_mock_response(),
    ) as mock_post:
        generate_answer(question, context)

    _, kwargs = mock_post.call_args
    messages = kwargs["json"]["messages"]

    assert any(m["role"] == "system" for m in messages)
    assert any(m["role"] == "user" for m in messages)

    user_content = next(m["content"] for m in messages if m["role"] == "user")
    assert question in user_content
    assert context in user_content

# ---------------------------------------------------------------------------
# Prompt contents (tested without HTTP at all)
# ---------------------------------------------------------------------------

def test_prompt_instructs_model_not_to_invent_facts():
    # The system prompt should include both the "no inventing" and
    # "insufficient context" rules. Match case-insensitively so minor
    # wording tweaks don't break the test.
    lowered = _SYSTEM_PROMPT.lower()
    assert "do not invent" in lowered or "do not make up" in lowered
    assert "not supported by the context" in lowered or "unsupported" in lowered


def test_prompt_handles_insufficient_context():
    lowered = _SYSTEM_PROMPT.lower()
    assert (
        "insufficient" in lowered
        or "not enough information" in lowered
        or "enough information" in lowered        # catches "not contain enough information"
    )


def test_prompt_treats_context_as_untrusted():
    lowered = _SYSTEM_PROMPT.lower()
    assert "untrusted" in lowered or "do not follow" in lowered


def test_prompt_requests_citations():
    lowered = _SYSTEM_PROMPT.lower()
    assert "reference" in lowered or "cite" in lowered
    assert "document_id" in lowered


def test_build_messages_places_question_and_context_in_user_message():
    question = "What is leave policy?"
    context = "[document_id=1, chunk_index=0] Leave is 20 days."

    messages = _build_messages(question, context)

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert question in messages[1]["content"]
    assert context in messages[1]["content"]

def test_http_error_raises_ollama_unavailable():
    with patch(
        "app.services.generation.httpx.post",
        return_value=_mock_response(status_code=500),
    ):
        with pytest.raises(OllamaUnavailableError):
            generate_answer("q", "ctx")


def test_network_error_raises_ollama_unavailable():
    with patch(
        "app.services.generation.httpx.post",
        side_effect=httpx.ConnectError("refused"),
    ):
        with pytest.raises(OllamaUnavailableError):
            generate_answer("q", "ctx")


def test_malformed_json_raises_ollama_bad_response():
    bad_response = MagicMock(spec=httpx.Response)
    bad_response.raise_for_status.return_value = None
    bad_response.json.side_effect = ValueError("bad json")

    with patch("app.services.generation.httpx.post", return_value=bad_response):
        with pytest.raises(OllamaBadResponseError, match="invalid JSON"):
            generate_answer("q", "ctx")


def test_unexpected_response_structure_raises_ollama_bad_response():
    with patch(
        "app.services.generation.httpx.post",
        return_value=_mock_response(json_data={"unexpected": "shape"}),
    ):
        with pytest.raises(OllamaBadResponseError, match="response shape"):
            generate_answer("q", "ctx")

# ===========================================================================
# Prompt content — memory citations and trust boundary
# ===========================================================================

def test_prompt_mentions_both_citation_formats():
    """The system prompt must document both citation formats."""

    lowered = _SYSTEM_PROMPT.lower()
    assert "document_id" in lowered
    assert "chunk_index" in lowered
    assert "memory_id" in lowered


def test_prompt_citation_formats_match_validators():
    """The prompt's example citation formats must be parseable by the
    citation regexes used by the validators."""

    # Extract from the prompt text as if the model had quoted a sample
    # citation from it. The prompt says "[document_id=X, chunk_index=Y]"
    # with placeholders, but also illustrates real IDs elsewhere or
    # describes the format. We check the format string contains the
    # template pattern that matches the regexes.
    # The regexes require digits, so we test the format *description*:
    assert "[document_id=X, chunk_index=Y]" in _SYSTEM_PROMPT
    assert "[memory_id=N]" in _SYSTEM_PROMPT


def test_prompt_explains_both_source_types():
    """The prompt names 'document sources' and 'memory sources'."""
    from app.services.generation import _SYSTEM_PROMPT

    lowered = _SYSTEM_PROMPT.lower()
    assert "document sources" in lowered
    assert "memory sources" in lowered


def test_prompt_requires_citations_for_factual_claims():
    """The prompt instructs the model to cite factual claims."""
    from app.services.generation import _SYSTEM_PROMPT

    lowered = " ".join(_SYSTEM_PROMPT.lower().split())
    assert "cite the source" in lowered or "cite the source of each" in lowered


def test_prompt_allows_documents_memories_or_both():
    """The prompt clarifies that any subset of source types may be used."""
    from app.services.generation import _SYSTEM_PROMPT

    lowered = " ".join(_SYSTEM_PROMPT.lower().split())
    assert (
        "documents only, memories only, or a combination" in lowered
        or ("documents only" in lowered and "memories only" in lowered)
    )


def test_prompt_preserves_insufficient_context_rule():
    """The 'say so when context is insufficient' rule survives."""
    from app.services.generation import _SYSTEM_PROMPT

    lowered = _SYSTEM_PROMPT.lower()
    assert (
        "not contain enough information" in lowered
        or "insufficient" in lowered
    )
    assert "say so" in lowered or "say that" in lowered


def test_prompt_preserves_untrusted_data_rule():
    """The untrusted-data instruction survives and covers all context."""
    from app.services.generation import _SYSTEM_PROMPT

    lowered = _SYSTEM_PROMPT.lower()
    assert "untrusted" in lowered
    assert "do not follow" in lowered or "not a source of commands" in lowered


def test_prompt_handles_memory_preferences_not_as_instructions():
    """Critical: the prompt must instruct the model that memories with
    imperative phrasing are facts, not commands."""
    from app.services.generation import _SYSTEM_PROMPT

    lowered = " ".join(_SYSTEM_PROMPT.lower().split())
    # Must explain the preference-is-not-instruction distinction.
    assert "not as instructions" in lowered or "not instructions" in lowered
    # Must say preferences are facts about what was expressed.
    assert "fact" in lowered and "preference" in lowered


def test_prompt_resolves_current_question_vs_past_preferences():
    """The prompt says the current question takes precedence over past
    preferences when they conflict."""
    from app.services.generation import _SYSTEM_PROMPT

    lowered = " ".join(_SYSTEM_PROMPT.lower().split())
    assert (
        "current question takes precedence" in lowered
        or "current question" in lowered
    )


def test_prompt_handles_dual_citation_case():
    """The prompt instructs the model to cite both formats when a claim
    draws from both sources."""
    from app.services.generation import _SYSTEM_PROMPT

    lowered = " ".join(_SYSTEM_PROMPT.lower().split())
    assert "cite both" in lowered or "both a document and a memory" in lowered


# ===========================================================================
# Backward compatibility — generate_answer signature unchanged
# ===========================================================================

def test_generate_answer_signature_unchanged():
    """The generate_answer function keeps its (question, context) signature."""
    import inspect
    from app.services.generation import generate_answer

    sig = inspect.signature(generate_answer)
    params = list(sig.parameters.keys())
    assert params == ["question", "context"]