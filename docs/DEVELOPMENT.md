# Development Guide

## Prerequisites

- Python 3.13.x (`pyproject.toml` requires >=3.13,<3.14)
- uv
- Docker Engine and Compose
- PostgreSQL with pgvector
- Ollama and the configured generation/embedding models

## Environment

Create a root `.env` file. Required values:

```dotenv
DATABASE_URL=postgresql+psycopg://adaptive_user:CHANGE_ME@localhost:5433/adaptive_documents
TEST_DATABASE_URL=postgresql+psycopg://adaptive_user:CHANGE_ME@localhost:5433/adaptive_documents_test
```

Optional settings:

| Variable | Default |
|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `GENERATION_MODEL` | `gemma4:latest-64k` |
| `EMBEDDING_MODEL` | `nomic-embed-text` |
| `APP_NAME` | `Adaptive Document Intelligence` |
| `DEBUG` | `false` |

Both database URLs are required by the settings class at import time. Environment names are case-insensitive; unknown keys are ignored.

## Start dependencies

```bash
docker compose up -d postgres
ollama pull gemma4:latest-64k
ollama pull nomic-embed-text
```

Compose maps host port 5433 to container port 5432. Change the development password before exposing the database beyond a local machine.

## Install and run

```bash
uv sync
uv run uvicorn app.main:app --app-dir src --reload
```

Open http://localhost:8000/docs.

## Tests

```bash
uv run pytest
uv run pytest -m integration
uv run pytest tests/test_retrieval.py
uv run pytest tests/test_claim_ingestion.py -k idempotent
```

The pytest configuration excludes tests marked `integration` by default. Integration tests may require Ollama and a real PostgreSQL database. Point `TEST_DATABASE_URL` at a disposable test database.

## Service design conventions

1. Keep HTTP concerns in `main.py`; reusable behavior belongs in `services/`.
2. Validate model output with explicit schemas before using it.
3. Keep source IDs and ownership under application control; do not trust LLM-generated provenance.
4. Translate transport failures to `OllamaUnavailableError` and malformed model output to `OllamaBadResponseError`.
5. Persistence services should flush but not commit.
6. Keep orchestration policy separate from model evaluation.
7. Test ordering, idempotency, source attribution, malformed output and rollback behavior.

## Prompt and model changes

Increment the claim extraction prompt version when a material prompt change should invalidate cached claims. Ensure the same model identifier is used in the extraction call, fingerprint and persisted provenance.

When changing embedding models, verify the vector dimension. Update both the dimension validation and `Vector(768)` schema, then regenerate existing embeddings.

## Production hardening checklist

- Replace local database credentials and keep secrets out of source control.
- Add authentication and authorization, including per-user document/memory access rules.
- Add request-size limits, rate limiting and model-call concurrency controls.
- Add database migrations, backups and restore procedures.
- Add row-level locking or equivalent concurrency control for concurrent memory supersession.
- Review logs for sensitive document text, prompts, credentials and model output.
- Define retention and deletion behavior for documents, chunks, claims, vectors and memories.
