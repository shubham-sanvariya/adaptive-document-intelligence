from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.services.embedding import generate_embedding


def search_similar_chunks(
    db: Session,
    query: str,
    *,
    limit: int = 5,
) -> list[DocumentChunk]:
    query_vec = generate_embedding(query)

    distance = DocumentChunk.embedding.cosine_distance(query_vec)

    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.embedding.is_not(None))
        .order_by(distance)
        .limit(limit)
    )

    return list(db.execute(stmt).scalars().all())