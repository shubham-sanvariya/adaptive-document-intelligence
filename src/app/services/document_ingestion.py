from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.services.chunking import chunk_text
from app.services.embedding import generate_embedding


def ingest_document_chunks(
    db: Session,
    document: Document,
    *,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[DocumentChunk]:
    pieces = chunk_text(document.content, chunk_size=chunk_size, overlap=overlap)

    chunks: list[DocumentChunk] = []
    for index, piece in enumerate(pieces):
        chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=index,
            content=piece,
            embedding=generate_embedding(piece),  # per-chunk, not per-document
        )
        chunks.append(chunk)

    db.add_all(chunks)
    db.flush()
    return chunks