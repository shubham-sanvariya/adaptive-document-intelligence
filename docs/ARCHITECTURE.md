# Architecture

## Overview

The application is a modular FastAPI backend. Routes coordinate service functions, SQLAlchemy models persist data in PostgreSQL, pgvector stores embeddings, and Ollama provides local model inference.

## Main modules

| Area | Location | Responsibility |
|---|---|---|
| HTTP API | `src/app/main.py` | Routes, dependency injection, transactions, error mapping |
| Settings | `src/app/core/config.py` | Environment-backed configuration |
| Database | `src/app/db/database.py` | Engine, session factory, declarative base |
| Models | `src/app/models/` | Document, chunk, claim, memory entities |
| Schemas | `src/app/schemas.py` | Pydantic API contracts |
| Chunking | `services/chunking.py` | Overlapping character windows |
| Ingestion | `services/document_ingestion.py` | Chunk creation and embeddings |
| Embeddings | `services/embedding.py` | Ollama embedding requests |
| Retrieval | `services/retrieval.py` | pgvector cosine-distance search |
| Generation | `services/generation.py` | Context-grounded chat generation |
| Citations | `services/citations.py` | Citation extraction and validation |
| Claims | `services/claim_*.py`, `services/claims.py` | Extraction, idempotency, persistence and retrieval |
| Contradictions | `services/contradiction_*.py` | Eligible-pair policy and LLM assessment |
| Memory | `services/memory_*.py` | Claim-grounded memory extraction and lifecycle |

## Document ingestion

`POST /documents` validates a document, inserts and flushes it to obtain its ID, then calls `ingest_document_chunks`. The chunker uses a default size of 1,000 characters and overlap of 150 characters. Each chunk receives a separate embedding from Ollama's `/api/embed` endpoint and is persisted with a zero-based chunk index. The route commits the document and chunks together.

The chunker is character-based rather than token-, paragraph- or page-aware. Empty or whitespace-only content produces no chunks.

## Embedding and retrieval

The embedding service calls `{OLLAMA_BASE_URL}/api/embed` with `EMBEDDING_MODEL`. It expects `embeddings[0]` to contain exactly 768 values. The SQLAlchemy model uses `Vector(768)`; both dimensions must be changed together if the embedding model changes.

Search embeds the query, computes cosine distance against non-null chunk vectors, orders by ascending distance and then chunk ID, and returns up to the requested limit. Retrieval does not invoke a chat model.

## Question answering

`POST /ask` retrieves relevant chunks. If none are found, it returns a no-context answer without calling Ollama. Otherwise it labels each context section with document ID and chunk index, calls Ollama's `/api/chat`, and instructs the model to use only the context, acknowledge insufficient evidence, cite sources, and treat context as untrusted data.

The citation service parses markers of the form `[document_id=12, chunk_index=3]` and checks them against retrieved chunks. This verifies source membership, not whether a citation semantically supports a sentence.

## Claim extraction

Claim extraction produces structured claims from individual chunks. Pydantic validates model output before persistence. Claim hashes deduplicate text within a chunk; the model name is retained as provenance.

Idempotency uses a SHA-256 fingerprint over canonical JSON containing exact chunk content, model name and extraction prompt version. Whitespace changes are significant. A material prompt change should increment the prompt version. Document-level ingestion processes chunks in chunk-index order and commits atomically; a failure rolls back the request.

## Contradiction detection

The orchestration service decides which claim pairs are eligible; the detector decides whether each pair contradicts. Cross-document pairs are eligible. Same-document pairs require `include_same_document=true` and must come from different chunks. Same-chunk pairs and identical claims are skipped. `max_pairs` limits eligible pairs rather than all theoretical combinations.

The detector validates structured model output and pair coverage, then constructs results from original application-side claims so provenance is not taken from model output. Findings are derived on demand, not persisted.

## Persistent memory

The memory extraction service selects useful claims and returns candidate records referencing input claims by positional index. The application validates indices and attaches source document/chunk identifiers itself. Memory types are FACT, PREFERENCE and SUMMARY. Persistence supports create, active retrieval and supersession. Supersession preserves historical chains and checks for cycles.

Memory services flush but do not commit. Duplicate detection and automatic supersession are not part of the extraction pipeline. Memory is not yet exposed through public HTTP routes.

## Error handling

| Exception | HTTP | Meaning |
|---|---:|---|
| `OllamaUnavailableError` | 503 | Transport failure or non-success model-service response |
| `OllamaBadResponseError` | 502 | Invalid JSON, response envelope or structured output |
| Missing document | 404 | Requested document does not exist |
| Invalid request | 422 | Pydantic/FastAPI validation failure |
| Invalid contradiction policy | 400 | Explicitly translated service-level ValueError |

## Transaction boundaries

Persistence services add and flush but do not commit. API routes own commits and rollbacks. This allows services to be composed into larger transactions. Callers must roll back after a mid-batch persistence failure.

## Deployment considerations

The visible implementation does not include authentication, authorization, rate limiting, background jobs, a migration framework or row-level locking for concurrent memory supersession. Add these before exposing the service to untrusted production traffic.
