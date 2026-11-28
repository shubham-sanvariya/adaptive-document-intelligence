# API Reference

Local base URL: `http://localhost:8000`. Interactive documentation is available at `/docs` and `/redoc`.

## Endpoint summary

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Create and index a document |
| GET | `/documents` | List documents |
| GET | `/documents/{document_id}` | Get one document |
| POST | `/search` | Semantic search |
| POST | `/ask` | Grounded question answering |
| POST | `/documents/{document_id}/claims/extract` | Extract document claims |
| POST | `/documents/contradictions/detect` | Detect contradictions |

## Create document

`POST /documents` — returns 201.

Request:

```json
{"title":"Support policy","content":"Support lasts 30 days.","source":"internal"}
```

- `title`: required, 1–200 characters.
- `content`: required, at least one character.
- `source`: optional string or null.

The route persists the document and creates embedded chunks in the same transaction.

## List documents

`GET /documents?skip=0&limit=20`

- `skip`: default 0, minimum 0.
- `limit`: default 20, range 1–100.

Returns an array of document records ordered newest first, with ID as tie-breaker.

## Get document

`GET /documents/{document_id}` — returns one document or 404 if it does not exist.

## Semantic search

`POST /search`

Request:

```json
{"query":"What is the support period?","limit":5}
```

- `query`: required, trimmed, 1–2,000 characters.
- `limit`: default 5, range 1–50.

Response:

```json
{
  "query":"What is the support period?",
  "results":[
    {
      "document_id":1,
      "chunk_id":7,
      "chunk_index":0,
      "content":"Support lasts 30 days.",
      "distance":0.12
    }
  ]
}
```

Distance is cosine distance; smaller values indicate closer vectors. Example values are illustrative.

## Ask a question

`POST /ask`

Request:

```json
{"question":"What is the support period?","limit":5}
```

- `question`: required, trimmed, 1–2,000 characters.
- `limit`: default 5, range 1–50.

Response shape:

```json
{
  "question":"What is the support period?",
  "answer":"Support lasts 30 days. [document_id=1, chunk_index=0]",
  "sources":[
    {
      "document_id":1,
      "chunk_id":7,
      "chunk_index":0,
      "content":"Support lasts 30 days."
    }
  ],
  "citation_validation":{
    "has_citations":true,
    "all_valid":true,
    "invalid_citations":[]
  }
}
```

If retrieval returns no chunks, the API returns a no-context answer, an empty source list and a valid empty citation report without making a generation request.

Citation validation checks whether each parsed document/chunk pair belongs to the retrieved set. It does not prove semantic entailment. `all_valid` is true when there are no invalid citations, including when the answer contains no citations.

## Extract claims

`POST /documents/{document_id}/claims/extract` — no body required.

Response:

```json
{"document_id":1,"chunks_processed":4,"claims_extracted":9}
```

Counts are illustrative. The extracted count includes claims served from the idempotent cache. The operation is document-atomic: on failure, the route rolls back.

## Detect contradictions

`POST /documents/contradictions/detect`

Request:

```json
{
  "document_id":null,
  "include_same_document":false,
  "max_pairs":50,
  "min_confidence":0.7
}
```

| Field | Default | Constraints |
|---|---:|---|
| `document_id` | null | Optional integer; if supplied, must exist |
| `include_same_document` | false | Boolean |
| `max_pairs` | 50 | 1–200 |
| `min_confidence` | 0.7 | 0.0–1.0 |

Different-document claims are eligible. Same-document claims are compared only when explicitly enabled and only across different chunks. Same-chunk and identical claims are skipped. The cap counts eligible pairs.

Response shape:

```json
{
  "detected":true,
  "contradictions":[
    {
      "claim_a":{
        "claim_text":"Warranty lasts 12 months.",
        "document_id":1,
        "chunk_index":0,
        "confidence":0.94
      },
      "claim_b":{
        "claim_text":"Warranty lasts 24 months.",
        "document_id":2,
        "chunk_index":1,
        "confidence":0.91
      },
      "explanation":"The statements specify different warranty durations.",
      "confidence":0.96
    }
  ]
}
```

When there are no findings, `detected` is false and the list is empty. Results are computed on demand and are not persisted.

## Error responses

| Status | Meaning |
|---:|---|
| 400 | Invalid contradiction pair policy or service-level input |
| 404 | Requested document not found |
| 422 | Request validation error |
| 502 | Ollama returned malformed or invalid output |
| 503 | Ollama is unavailable or returned a non-success HTTP status |

## Not currently exposed as HTTP endpoints

Memory candidate extraction, memory creation, active-memory retrieval and memory supersession are service-layer capabilities only.
