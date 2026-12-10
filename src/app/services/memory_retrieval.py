import math

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.memory import Memory, MemoryType
from app.services.embedding import generate_embedding


def search_memories_by_vector(
    db: Session,
    query_vec: list[float],
    *,
    user_id: int | None = None,
    memory_type: MemoryType | None = None,
    embedding_model: str | None = None,
    max_distance: float | None = None,
    limit: int = 10,
) -> list[tuple[Memory, float]]:
    """Semantic search over active memories by precomputed query vector.

    The caller is responsible for generating `query_vec` with the same
    embedding model used for the stored memory vectors. This function
    only builds and executes the query.

    Args:
      - query_vec: a precomputed embedding. Must have length
        ``EXPECTED_DIMENSIONS``.
      - user_id: None means NULL scope; an int filters to that user.
      - memory_type: optional type filter.
      - embedding_model: model to filter on. Defaults to
        ``settings.EMBEDDING_MODEL``. Must match the model used to
        generate `query_vec`, or distances will be meaningless.
      - max_distance: optional cosine-distance ceiling.
      - limit: maximum results. Must be >= 1.

    Raises:
      - ValueError on invalid limit, max_distance, or query_vec.
    """
    # Validation
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if max_distance is not None:
        if (
            isinstance(max_distance, bool)
            or not isinstance(max_distance, (int, float))
            or not math.isfinite(max_distance)
            or max_distance < 0
        ):
            raise ValueError("max_distance must be a finite non-negative number")
    _validate_query_vec(query_vec)

    resolved_model = embedding_model or settings.EMBEDDING_MODEL

    distance = Memory.embedding.cosine_distance(query_vec).label("distance")

    stmt = (
        select(Memory, distance)
        .where(Memory.active.is_(True))
        .where(Memory.embedding.is_not(None))
        .where(Memory.embedding_model == resolved_model)
        .order_by(distance, Memory.id)
        .limit(limit)
    )

    if user_id is None:
        stmt = stmt.where(Memory.user_id.is_(None))
    else:
        stmt = stmt.where(Memory.user_id == user_id)

    if memory_type is not None:
        stmt = stmt.where(Memory.memory_type == memory_type)

    if max_distance is not None:
        stmt = stmt.where(distance <= max_distance)

    rows = db.execute(stmt).all()
    return [(mem, float(dist)) for mem, dist in rows]


def search_memories(
    db: Session,
    query: str,
    *,
    user_id: int | None = None,
    memory_type: MemoryType | None = None,
    embedding_model: str | None = None,
    max_distance: float | None = None,
    limit: int = 10,
) -> list[tuple[Memory, float]]:
    """Semantic memory search (text-based wrapper).

    Generates a query embedding and delegates to
    ``search_memories_by_vector``. Preserved for backward compatibility
    with existing callers.

    Raises:
      - ValueError on invalid input.
      - OllamaUnavailableError / OllamaBadResponseError from
        generate_embedding.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    resolved_model = embedding_model or settings.EMBEDDING_MODEL
    query_vec = generate_embedding(query, model=resolved_model)

    return search_memories_by_vector(
        db,
        query_vec,
        user_id=user_id,
        memory_type=memory_type,
        embedding_model=resolved_model,
        max_distance=max_distance,
        limit=limit,
    )


# ---------------------------------------------------------------------------
# Shared validation helper
# ---------------------------------------------------------------------------

def _validate_query_vec(query_vec: list[float]) -> None:
    """Validate that query_vec is a list of floats of the expected dimension."""
    from app.services.embedding import EXPECTED_DIMENSIONS

    if not isinstance(query_vec, list):
        raise ValueError("query_vec must be a list")
    if len(query_vec) != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"query_vec must have {EXPECTED_DIMENSIONS} dimensions, "
            f"got {len(query_vec)}"
        )
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in query_vec):
        raise ValueError("query_vec must contain only numeric values")