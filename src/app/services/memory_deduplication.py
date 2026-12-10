import logging
import math

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.memory import Memory
from app.services.memory_retrieval import search_memories_by_vector

logger = logging.getLogger(__name__)


def find_similar_memories(
    db: Session,
    memory: Memory,
    *,
    max_distance: float | None = 0.15,
    limit: int = 5,
) -> list[tuple[Memory, float]]:
    """Find active memories similar to `memory` for potential deduplication.

    Searches the same user scope and embedding model as `memory`,
    excluding `memory` itself. Returns up to `limit` candidates with
    their cosine distances, ordered by distance ascending.

    Does NOT supersede, delete, or modify anything. The caller decides
    whether any candidate represents a true duplicate. Semantic
    similarity can mean "duplicate" or merely "related" — this function
    only surfaces candidates for review.

    Args:
      - memory: a flushed memory with an embedding. Duplicate detection
        requires the vector; the function rejects unembedded memories.
      - max_distance: cosine distance threshold. Default 0.15 captures
        near-paraphrases, excludes distinct facts. Pass None to see all
        active memories ranked by similarity.
      - limit: maximum number of candidates to return.

    Raises:
      - ValueError if memory is unflushed, unembedded, or missing an
        embedding_model.
    """
    if memory.id is None:
        raise ValueError(
            "memory must be flushed (have an id) before duplicate detection"
        )
    if memory.embedding is None:
        raise ValueError(
            f"memory {memory.id} has no embedding; "
            f"embed it before duplicate detection"
        )
    if memory.embedding_model is None:
        raise ValueError(
            f"memory {memory.id} has no embedding_model; "
            f"embed it before duplicate detection"
        )

    if not memory.active:
        raise ValueError(
            f"memory {memory.id} is inactive; duplicate detection requires "
            f"an active memory"
        )

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")

    if max_distance is not None:
        if (
            isinstance(max_distance, bool)
            or not isinstance(max_distance, (int, float))   # ← must be (int, float), not int
            or not math.isfinite(max_distance)
            or max_distance < 0
        ):
            raise ValueError("max_distance must be a finite non-negative number")

    # Fetch one extra so the exclusion of `memory` itself doesn't shrink
    # the result below `limit` when the memory is in the top-K.
    candidates = search_memories_by_vector(
        db,
        memory.embedding,
        user_id=memory.user_id,
        memory_type=None,          # match across all memory types
        embedding_model=memory.embedding_model,
        max_distance=max_distance,
        limit=limit + 1,
    )

    # Filter out the memory itself. Its own content produces its own
    # embedding, so it appears first (distance 0) without this filter.
    result = [(m, d) for m, d in candidates if m.id != memory.id]

    return result[:limit]