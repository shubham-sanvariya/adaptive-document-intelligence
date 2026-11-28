# Data Model

PostgreSQL stores application records; pgvector stores 768-dimensional chunk embeddings.

## Relationships

```text
Document 1 --- * DocumentChunk 1 --- * Claim
Document 1 --- * Memory (optional source reference)
Memory  * --- 0..1 Memory (superseded_by self-reference)
```

## documents

- `id`: integer primary key.
- `title`: required varchar(200).
- `content`: required text.
- `source`: nullable varchar(500).
- `created_at`: server-generated timestamp with timezone.

## document_chunks

- `id`: integer primary key.
- `document_id`: required FK to documents, indexed, ON DELETE CASCADE.
- `chunk_index`: zero-based index within the document.
- `content`: required text.
- `embedding`: nullable pgvector `vector(768)`.
- `extracted_claims_hash`: nullable 64-character fingerprint, indexed.
- `created_at`: server-generated timestamp.

A unique constraint covers `(document_id, chunk_index)`. Chunks are deleted with their document.

## claims

- `id`: integer primary key.
- `chunk_id`: required FK to document_chunks, indexed, ON DELETE CASCADE.
- `claim_text`: required text.
- `claim_hash`: required SHA-256 digest.
- `confidence`: nullable float constrained to [0, 1].
- `extracted_by_model`: required varchar(100).
- `created_at`: server-generated timestamp.

A unique constraint covers `(chunk_id, claim_hash)`. Hashing stripped claim text preserves case and punctuation. Claim retrieval joins through the chunk to recover document and chunk provenance.

## memories

- `id`: integer primary key.
- `user_id`: nullable integer, indexed.
- `memory_type`: enum FACT, PREFERENCE or SUMMARY.
- `content`: required text.
- `source_document_id`: nullable FK to documents, ON DELETE SET NULL.
- `source_chunk_index`: nullable non-negative integer.
- `confidence`: nullable float constrained to [0, 1].
- `active`: required boolean, defaults true, indexed.
- `superseded_by`: nullable self-referencing FK, ON DELETE SET NULL.
- `created_at`, `updated_at`: timestamps.

Composite index: `ix_memories_user_active_type(user_id, active, memory_type)`.

A source chunk index requires a source document ID at the service boundary. This is not a database check constraint because deleting a document sets its FK to NULL while preserving historical chunk metadata.

## Invariants and lifecycle

### Embeddings

The embedding service expects 768 dimensions and the ORM declares `Vector(768)`. A model change that alters dimensions requires updating both definitions and regenerating existing vectors.

### Claim idempotency

The extraction fingerprint is SHA-256 over canonical JSON containing exact chunk content, model name and extraction prompt version. Whitespace is significant. The prompt version is incremented manually when extraction semantics materially change.

### Memory scope

For active-memory retrieval, `user_id=None` means filter for SQL NULL scope, not “do not filter”. An integer selects that user's memories. This prevents accidental cross-user leakage.

### Supersession

A new memory starts active with no supersession target. Superseding it marks the old memory inactive and links it to the new one. Chains are preserved (A → B → C). The service checks existence, distinct IDs, active states, matching user scope and cycle safety. It detects corrupted cycles and rejects chains beyond its hop limit.

### Transactions

Persistence services flush but do not commit. The caller owns commit/rollback. A successful flush is not durable until the caller commits. Roll back after a partial batch failure.
