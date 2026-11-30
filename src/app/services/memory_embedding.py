import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.memory import Memory
from app.services.embedding import generate_embedding

logger = logging.getLogger(__name__)


def embed_memory(
    db: Session,
    memory: Memory,
    *,
    model: str | None = None,
) -> Memory:
    """Generate an embedding for `memory` and store it on the row."""
    if memory.id is None:
        raise ValueError(
            "memory must be flushed (have an id) before embedding"
        )

    if memory.embedding is not None:
        raise ValueError(
            f"memory {memory.id} already has an embedding; "
            f"refusing to overwrite"
        )

    resolved_model = model or settings.EMBEDDING_MODEL

    vec = generate_embedding(memory.content, model=resolved_model)

    memory.embedding = vec
    memory.embedding_model = resolved_model
    db.flush()

    return memory


def embed_memories(
    db: Session,
    memories: list[Memory],
    *,
    model: str | None = None,
) -> list[Memory]:
    """Embed each memory, failing on the first error."""
    for memory in memories:
        embed_memory(db, memory, model=model)
    return memories


def backfill_memory_embeddings(
    db: Session,
    *,
    model: str | None = None,
    batch_size: int = 50,
) -> int:
    """Embed all active memories missing embeddings."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    resolved_model = model or settings.EMBEDDING_MODEL
    count = 0

    while True:
        batch = list(
            db.scalars(
                select(Memory)
                .where(Memory.active.is_(True))
                .where(Memory.embedding.is_(None))
                .order_by(Memory.id)
                .limit(batch_size)
            ).all()
        )
        if not batch:
            break

        for memory in batch:
            embed_memory(db, memory, model=resolved_model)
            count += 1

    return count