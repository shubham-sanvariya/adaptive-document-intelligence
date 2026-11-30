from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.services.embedding import EXPECTED_DIMENSIONS, generate_embedding
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError


def _mock_response(*, status_code=200, json_data=None) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data or {"embeddings": [[0.1] * EXPECTED_DIMENSIONS]}

    if 200 <= status_code < 300:
        resp.raise_for_status.return_value = None
    else:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"HTTP {status_code}",
            request=httpx.Request("POST", "http://localhost:11434/api/embed"),
            response=resp,
        )
    return resp


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_valid_text_returns_768_dimensional_vector():
    fake_vector = [0.1] * EXPECTED_DIMENSIONS
    with patch(
        "app.services.embedding.httpx.post",
        return_value=_mock_response(json_data={"embeddings": [fake_vector]}),
    ) as mock_post:
        result = generate_embedding("Hello, world!")

    assert isinstance(result, list)
    assert len(result) == EXPECTED_DIMENSIONS
    assert result == fake_vector
    mock_post.assert_called_once()


def test_request_payload_contains_model_and_input():
    with patch(
        "app.services.embedding.httpx.post",
        return_value=_mock_response(),
    ) as mock_post:
        generate_embedding("The quick brown fox")

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["input"] == "The quick brown fox"
    assert kwargs["json"]["model"]  # non-empty
    assert kwargs["timeout"] == 30


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_empty_text_raises_value_error():
    with pytest.raises(ValueError):
        generate_embedding("")


def test_whitespace_only_text_raises_value_error():
    with pytest.raises(ValueError):
        generate_embedding("   \n\t  ")


def test_http_error_raises_ollama_unavailable():
    with patch(
        "app.services.embedding.httpx.post",
        return_value=_mock_response(status_code=500),
    ):
        with pytest.raises(OllamaUnavailableError, match="embedding service"):
            generate_embedding("some text")


def test_network_error_raises_ollama_unavailable():
    with patch(
        "app.services.embedding.httpx.post",
        side_effect=httpx.ConnectError("connection refused"),
    ):
        with pytest.raises(OllamaUnavailableError, match="embedding service"):
            generate_embedding("some text")


def test_timeout_raises_ollama_unavailable():
    with patch(
        "app.services.embedding.httpx.post",
        side_effect=httpx.TimeoutException("timed out"),
    ):
        with pytest.raises(OllamaUnavailableError):
            generate_embedding("some text")


def test_malformed_json_raises_ollama_bad_response():
    bad_response = MagicMock(spec=httpx.Response)
    bad_response.raise_for_status.return_value = None
    bad_response.json.side_effect = ValueError("Expecting value")

    with patch("app.services.embedding.httpx.post", return_value=bad_response):
        with pytest.raises(OllamaBadResponseError, match="invalid JSON"):
            generate_embedding("some text")


def test_unexpected_dimension_raises_ollama_bad_response():
    wrong = [0.1] * 512
    with patch(
        "app.services.embedding.httpx.post",
        return_value=_mock_response(json_data={"embeddings": [wrong]}),
    ):
        with pytest.raises(OllamaBadResponseError, match="768"):
            generate_embedding("some text")


def test_wrong_json_shape_raises_ollama_bad_response():
    with patch(
        "app.services.embedding.httpx.post",
        return_value=_mock_response(json_data={"unexpected": "shape"}),
    ):
        with pytest.raises(OllamaBadResponseError, match="response shape"):
            generate_embedding("some text")

def test_generate_embedding_uses_custom_model():
    """Custom model is used in the request payload."""
    fake_response = MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={
            "embeddings": [[0.1] * 768]
        }),
    )

    with patch(
        "app.services.embedding.httpx.post",
        return_value=fake_response,
    ) as mock_post:
        generate_embedding("text", model="custom-model")

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == "custom-model"


def test_generate_embedding_defaults_to_settings_model():
    """Without a model argument, settings.EMBEDDING_MODEL is used."""
    from app.core.config import settings

    fake_response = MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={
            "embeddings": [[0.1] * 768]
        }),
    )

    with patch(
        "app.services.embedding.httpx.post",
        return_value=fake_response,
    ) as mock_post:
        generate_embedding("text")

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == settings.EMBEDDING_MODEL