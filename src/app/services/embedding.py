import httpx

from app.core.config import settings
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError

EXPECTED_DIMENSIONS = 768
REQUEST_TIMEOUT_SECONDS = 30


def generate_embedding(
    text: str,
    *,
    model: str | None = None,
) -> list[float]:
    """Generate an embedding vector for `text`.

    ``model`` defaults to ``settings.EMBEDDING_MODEL``.

    Raises:
      - ValueError if `text` is empty or whitespace-only.
      - OllamaUnavailableError on transport failures (connection, timeout,
        non-2xx HTTP status).
      - OllamaBadResponseError on malformed responses (non-JSON, wrong
        shape, wrong dimension).
    """
    if not text.strip():
        raise ValueError("text must not be empty or whitespace-only")

    resolved_model = model or settings.EMBEDDING_MODEL

    url = f"{settings.OLLAMA_BASE_URL}/api/embed"
    payload = {
        "model": resolved_model,
        "input": text,
    }

    try:
        response = httpx.post(url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(
            f"Could not reach the embedding service: {exc.__class__.__name__}"
        ) from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise OllamaBadResponseError(
            f"Embedding service returned invalid JSON: {exc}"
        ) from exc

    try:
        embedding = data["embeddings"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise OllamaBadResponseError(
            f"Unexpected response shape from embedding service: {data!r}"
        ) from exc

    if len(embedding) != EXPECTED_DIMENSIONS:
        raise OllamaBadResponseError(
            f"Expected embedding of {EXPECTED_DIMENSIONS} dimensions, "
            f"got {len(embedding)}."
        )

    return [float(x) for x in embedding]