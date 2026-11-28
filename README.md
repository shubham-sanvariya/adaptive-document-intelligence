# Adaptive Document Intelligence

A local-first document intelligence backend combining retrieval-augmented generation (RAG), semantic search, source-validated citations, structured claim extraction, contradiction detection, and persistent memory services.

## Stack

- Python 3.13, FastAPI, Pydantic and pydantic-settings
- SQLAlchemy 2.x, PostgreSQL 16 and pgvector
- Ollama for chat generation, embeddings, claim extraction and analysis
- HTTPX, uv and pytest

## Capabilities

- Ingest text documents, split them into overlapping chunks and embed each chunk.
- Search chunks by pgvector cosine distance.
- Answer questions using retrieved context and return source chunks.
- Validate generated citation identifiers against retrieved sources.
- Extract, validate, deduplicate and persist claims per chunk.
- Detect contradictions across eligible claim pairs.
- Extract grounded FACT, PREFERENCE and SUMMARY memory candidates and manage their lifecycle through service functions.

Memory services are implemented at the service layer but are not currently exposed as HTTP endpoints.

## Quick start

Requirements: Python 3.13, uv, Docker Compose, and Ollama.

1. Clone the repository and enter its directory.
2. Create a `.env` file:

```dotenv
DATABASE_URL=postgresql+psycopg://adaptive_user:CHANGE_ME@localhost:5433/adaptive_documents
TEST_DATABASE_URL=postgresql+psycopg://adaptive_user:CHANGE_ME@localhost:5433/adaptive_documents_test
OLLAMA_BASE_URL=http://localhost:11434
GENERATION_MODEL=gemma4:latest-64k
EMBEDDING_MODEL=nomic-embed-text
APP_NAME=Adaptive Document Intelligence
DEBUG=false
```

3. Start PostgreSQL with pgvector:

```bash
docker compose up -d postgres
```

4. Pull the configured Ollama models:

```bash
ollama pull gemma4:latest-64k
ollama pull nomic-embed-text
```

5. Install dependencies and start the API:

```bash
uv sync
uv run uvicorn app.main:app --app-dir src --reload
```

API docs: http://localhost:8000/docs

The Compose service exposes PostgreSQL on host port 5433. Its development credentials are defined in `compose.yml`; change them before use outside a local environment.

## Example

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"title":"Policy","content":"Support lasts 30 days.","source":"internal"}'

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How long does support last?","limit":5}'
```

## Main endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Create and index a document |
| GET | `/documents` | List documents |
| GET | `/documents/{document_id}` | Retrieve a document |
| POST | `/search` | Semantic chunk search |
| POST | `/ask` | Grounded question answering |
| POST | `/documents/{document_id}/claims/extract` | Extract claims |
| POST | `/documents/contradictions/detect` | Detect claim contradictions |

See [API reference](docs/API.md), [architecture](docs/ARCHITECTURE.md), [data model](docs/DATA_MODEL.md), and [development guide](docs/DEVELOPMENT.md).

## Design notes

- Chunking is character-based: 1,000 characters with 150 characters overlap by default.
- Embeddings are expected to be 768-dimensional; the model and `Vector(768)` schema must agree.
- Search orders cosine distance ascending, with chunk ID as a deterministic tie-breaker.
- Claim extraction fingerprints include exact chunk content, model name and prompt version.
- Persistence services flush but do not commit; the caller owns transaction boundaries.
- Contradiction findings are computed on demand and are not persisted.
- Citation validation verifies source membership, not semantic entailment.
- No authentication, authorization, file parser/upload API or migration framework is currently present.

## Tests

```bash
uv run pytest
uv run pytest -m integration
```

The default pytest configuration excludes tests marked `integration`. Integration tests require external services and a dedicated test database.

## License

No license file was present when this documentation was generated. Add a license if you intend to specify reuse and distribution terms.
