from sqlalchemy import select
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

def get_active_memories(
    db: Session,
    *,
    user_id: int | None = None,
    memory_type: MemoryType | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Memory]:
    """Retrieve active memories with optional filters and pagination.

    ``user_id`` semantics:
      - ``None`` filters to memories where ``user_id IS NULL`` (the
        single-user/global scope).
      - An integer filters to memories belonging to that user.
    This intentionally does NOT mean "no filter" — memories from
    different users must never mix.

    Only ``active=True`` memories are returned. Ordering is deterministic:
    newest ``created_at`` first, ties broken by highest ``id`` first.

    Does not modify the database.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if offset < 0:
        raise ValueError("offset must be >= 0")

    stmt = (
        select(Memory)
        .where(Memory.active.is_(True))
        .order_by(Memory.created_at.desc(), Memory.id.desc())
        .limit(limit)
        .offset(offset)
    )

    # user_id filter — None means NULL scope, not "no filter".
    if user_id is None:
        stmt = stmt.where(Memory.user_id.is_(None))
    else:
        stmt = stmt.where(Memory.user_id == user_id)

    if memory_type is not None:
        stmt = stmt.where(Memory.memory_type == memory_type)

    return list(db.scalars(stmt).all())