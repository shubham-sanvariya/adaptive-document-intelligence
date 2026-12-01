import math

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.memory import Memory, MemoryType
from app.services.embedding import generate_embedding


def _search_by_vector(
    db: Session,
    query_vec: list[float],
    *,
    user_id: int | None,
    memory_type: MemoryType | None,
    embedding_model: str,
    max_distance: float | None,
    limit: int,
) -> list[tuple[Memory, float]]:
    """Shared query path for search_memories and find_similar_memories.

    The caller is responsible for validating inputs and for generating
    the query vector. This function only constructs and executes the
    query.
    """
    distance = Memory.embedding.cosine_distance(query_vec).label("distance")

    stmt = (
        select(Memory, distance)
        .where(Memory.active.is_(True))
        .where(Memory.embedding.is_not(None))
        .where(Memory.embedding_model == embedding_model)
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
    """..."""
    # All validation unchanged.
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if max_distance is not None:
        if not math.isfinite(max_distance) or max_distance < 0:
            raise ValueError("max_distance must be finite and non-negative")

    resolved_model = embedding_model or settings.EMBEDDING_MODEL
    query_vec = generate_embedding(query, model=resolved_model)

    return _search_by_vector(
        db,
        query_vec,
        user_id=user_id,
        memory_type=memory_type,
        embedding_model=resolved_model,
        max_distance=max_distance,
        limit=limit,
    )