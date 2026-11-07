import hashlib
import json
import logging

from app.models import DocumentChunk

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT_VERSION = "v1"


def compute_extraction_hash(
    chunk: DocumentChunk,
    *,
    model: str,
    prompt_version: str,
) -> str:
    """Deterministic SHA-256 hex digest of the extraction configuration.

    Serializes ``content``, ``model``, and ``prompt_version`` to a
    canonical JSON string and hashes its UTF-8 bytes. Identical
    inputs always produce identical hashes; any change to any of the
    three inputs produces a different hash.

    Fields intentionally NOT hashed: chunk_id, document_id, chunk_index,
    timestamps, and any runtime state — none of these affect the
    extraction output, so including them would break idempotency.
    """
    payload = json.dumps(
        {
            "content": chunk.content,
            "model": model,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()