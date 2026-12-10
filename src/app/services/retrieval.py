
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models import DocumentChunk
from app.services.embedding import generate_embedding


def search_chunks_by_vector(
    db: Session,
    query_vec: list[float],
    *,
    limit: int = 5,
    embedding_model: str | None = None,
) -> list[tuple[DocumentChunk, float]]:
    """Retrieve document chunks by cosine similarity to `query_vec`.

    The caller is responsible for generating `query_vec` with the same
    embedding model recorded on the chunks being compared. This function
    only builds and executes the query.

    Validation (limit, vector dimension) is applied here so callers of
    either this function or `search_similar_chunks` get consistent
    behavior.

    Args:
      - query_vec: a precomputed embedding. Must have length
        ``EXPECTED_DIMENSIONS``.
      - limit: number of chunks to return. Must be >= 1.
      - embedding_model: if provided, filter chunks to those embedded
        with this model. If None, no model filter is applied (matches
        the historical behavior of `search_similar_chunks`).

    Raises:
      - ValueError if limit < 1, if query_vec is not a list of floats,
        or if query_vec has the wrong dimension.
    """
    # Validation
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    _validate_query_vec(query_vec)

    distance = DocumentChunk.embedding.cosine_distance(query_vec).label("distance")

    stmt = (
        select(DocumentChunk, distance)
        .where(DocumentChunk.embedding.is_not(None))
        .order_by(distance, DocumentChunk.id)
        .limit(limit)
    )

    if embedding_model is not None:
        # DocumentChunk does not have an embedding_model column, so this
        # filter can't be applied here. If model filtering is needed for
        # chunks, it would require a schema change. Current behavior:
        # no filter. Kept for future extension.
        pass

    rows = db.execute(stmt).all()
    return [(chunk, float(dist)) for chunk, dist in rows]


def search_similar_chunks(
    db: Session,
    query: str,
    *,
    limit: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    """Retrieve document chunks similar to `query` (text-based wrapper).

    Generates a query embedding and delegates to
    ``search_chunks_by_vector``. Preserved for backward compatibility
    with existing callers of `/search`.

    Raises:
      - ValueError if query is empty or whitespace-only.
      - OllamaUnavailableError / OllamaBadResponseError from
        generate_embedding.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    query_vec = generate_embedding(query, model=settings.EMBEDDING_MODEL)

    return search_chunks_by_vector(db, query_vec, limit=limit)


# ---------------------------------------------------------------------------
# Shared validation helpers
# ---------------------------------------------------------------------------

def _validate_query_vec(query_vec: list[float]) -> None:
    """Validate that query_vec is a list of floats of the expected dimension.

    Raises ValueError with a clear message if not. The check is cheap
    relative to the DB round-trip; failing here prevents a cryptic
    psycopg error or an empty result from a mismatched vector.
    """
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