import httpx

from app.core.config import settings

EXPECTED_DIMENSIONS = 768
REQUEST_TIMEOUT_SECONDS = 30


def generate_embedding(text: str) -> list[float]:
    if not text.strip():
        raise ValueError("text must not be empty or whitespace-only")

    url = f"{settings.OLLAMA_BASE_URL}/api/embed"
    payload = {
        "model": settings.EMBEDDING_MODEL,
        "input": text,
    }

    response = httpx.post(url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()

    data = response.json()
    try:
        embedding = data["embeddings"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            f"Unexpected response shape from Ollama: {data!r}"
        ) from exc

    if len(embedding) != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"Expected embedding of {EXPECTED_DIMENSIONS} dimensions, "
            f"got {len(embedding)}. Check EMBEDDING_MODEL setting."
        )

    return [float(x) for x in embedding]