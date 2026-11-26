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


def _would_create_cycle(
    db: Session,
    old_memory_id: int,
    new_memory_id: int,
    max_hops: int = 100,
) -> bool:
    """Walk the supersession chain from new_memory_id.

    Return True if old_memory_id is reachable — the operation would create
    a cycle.

    Raises ValueError on two distinct failure modes:
      - The existing chain contains a cycle (visited-set detection).
      - The chain exceeds ``max_hops`` without reaching a terminal memory.

    Both cases mean the operation cannot be verified as safe; refusing
    is preferable to silently allowing a potentially-cyclic supersession.
    """
    visited: set[int] = set()
    current_id = new_memory_id
    hops = 0

    while current_id is not None:
        if current_id == old_memory_id:
            return True

        if current_id in visited:
            raise ValueError(
                f"existing supersession chain contains a cycle "
                f"at memory {current_id}; refusing to proceed"
            )
        visited.add(current_id)

        if hops >= max_hops:
            raise ValueError(
                f"supersession chain from memory {new_memory_id} exceeds "
                f"max_hops={max_hops}; cannot verify the operation is safe. "
                f"The chain may be corrupted."
            )

        current = db.get(Memory, current_id)
        if current is None:
            return False

        current_id = current.superseded_by
        hops += 1

    return False


def supersede_memory(
    db: Session,
    *,
    old_memory_id: int,
    new_memory_id: int,
) -> tuple[Memory, Memory]:
    """Mark `old_memory_id` as superseded by `new_memory_id`.

    Chain preservation: A → B → C keeps A pointing to B (not C),
    retaining the historical context of each supersession decision.

    Does NOT commit. The caller owns the transaction.

    Raises ValueError on:
      - old_memory_id == new_memory_id.
      - old or new memory doesn't exist.
      - old memory is already inactive.
      - new memory is inactive.
      - cross-user supersession.
      - the operation would create a cycle, or the chain is too
        long/corrupted to verify.

    Concurrency note:
      Uses optimistic reads (no SELECT ... FOR UPDATE). Concurrent
      calls superseding the same old memory can race: both may read
      `old` as active, both may proceed, and the second flush
      overwrites the first. In a single-user deployment, this is not
      a concern. Before multi-user or multi-worker deployment, add
      row-level locking by replacing `db.get(Memory, ...)` with
      `db.execute(select(Memory).where(...).with_for_update())`.
    """
    if old_memory_id == new_memory_id:
        raise ValueError(
            "old_memory_id and new_memory_id must be different"
        )

    old = db.get(Memory, old_memory_id)
    if old is None:
        raise ValueError(f"old memory {old_memory_id} not found")

    new = db.get(Memory, new_memory_id)
    if new is None:
        raise ValueError(f"new memory {new_memory_id} not found")

    if not old.active:
        raise ValueError(
            f"old memory {old_memory_id} is already inactive"
        )

    if not new.active:
        raise ValueError(
            f"new memory {new_memory_id} is inactive; cannot supersede with it"
        )

    if old.user_id != new.user_id:
        raise ValueError(
            f"cross-user supersession is not allowed: "
            f"old memory belongs to user {old.user_id}, "
            f"new memory belongs to user {new.user_id}"
        )

    if _would_create_cycle(db, old_memory_id, new_memory_id):
        raise ValueError("supersession would create a cycle")

    old.active = False
    old.superseded_by = new.id
    db.flush()

    return old, new