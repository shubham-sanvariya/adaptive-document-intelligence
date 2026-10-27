from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.services.embedding import generate_embedding


def search_similar_chunks(
    db: Session,
    query: str,
    *,
    limit: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    """Return (chunk, cosine_distance) pairs ordered by distance ascending.

    Chunks without embeddings are excluded. Does not call any language model.
    """
    query_vec = generate_embedding(query)

    distance = DocumentChunk.embedding.cosine_distance(query_vec).label("distance")

    stmt = (
        select(DocumentChunk, distance)
        .where(DocumentChunk.embedding.is_not(None))
        .order_by(distance, DocumentChunk.id)
        .limit(limit)
    )

    rows = db.execute(stmt).all()
    return [(chunk, float(dist)) for chunk, dist in rows]