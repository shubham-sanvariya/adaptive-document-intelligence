from sqlalchemy.orm import Session

from app.models.memory import Memory, MemoryType


def create_memory(
    db: Session,
    *,
    content: str,
    memory_type: MemoryType,
    user_id: int | None = None,
    source_document_id: int | None = None,
    source_chunk_index: int | None = None,
    confidence: float | None = None,
) -> Memory:
    # 1. Type check on content.
    if not isinstance(content, str):
        raise ValueError("content must be a string")

    # 2. Content non-empty after stripping.
    stripped = content.strip()
    if not stripped:
        raise ValueError("content must not be empty or whitespace-only")

    # 3. Type check on memory_type.
    if not isinstance(memory_type, MemoryType):
        raise ValueError("memory_type must be a MemoryType")

    # 4. Confidence in range.
    if confidence is not None and not (0.0 <= confidence <= 1.0):
        raise ValueError("confidence must be between 0.0 and 1.0")

    # 5. Source consistency.
    if source_chunk_index is not None and source_document_id is None:
        raise ValueError("source_chunk_index requires source_document_id")

    # 6. Non-negative chunk index.
    if source_chunk_index is not None and source_chunk_index < 0:
        raise ValueError("source_chunk_index must be non-negative")

    memory = Memory(
        user_id=user_id,
        memory_type=memory_type,
        content=stripped,
        source_document_id=source_document_id,
        source_chunk_index=source_chunk_index,
        confidence=confidence,
        active=True,
        superseded_by=None,
    )
    db.add(memory)
    db.flush()

    return memory