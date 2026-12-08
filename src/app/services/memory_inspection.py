import logging

from sqlalchemy.orm import Session

from app.models.memory import Memory


logger = logging.getLogger(__name__)


def get_memory_by_id(db: Session, memory_id: int) -> Memory | None:
    """Fetch a memory by ID, including inactive (superseded) ones."""
    return db.get(Memory, memory_id)


def get_memory_history(
    db: Session,
    memory: Memory,
    *,
    max_depth: int = 50,
) -> tuple[list[Memory], bool]:
    """Return the supersession chain of `memory`, ordered by created_at.

    Returns (chain, truncated). truncated is True if the walk hit
    max_depth without reaching a terminal memory in either direction.
    """
    collected: dict[int, Memory] = {memory.id: memory}
    truncated = False

    # Walk backward via `supersedes`.
    to_visit = list(memory.supersedes)
    depth = 0
    while to_visit:
        if depth >= max_depth:
            truncated = True
            break
        next_batch = []
        for pred in to_visit:
            if pred.id in collected:
                continue
            collected[pred.id] = pred
            next_batch.extend(pred.supersedes)
        to_visit = next_batch
        depth += 1

    # Walk forward via `superseded_by_memory`.
    current = memory
    depth = 0
    while current.superseded_by_memory is not None:
        if depth >= max_depth:
            truncated = True
            break
        next_mem = current.superseded_by_memory
        if next_mem.id in collected:
            break
        collected[next_mem.id] = next_mem
        current = next_mem
        depth += 1

    chain = sorted(collected.values(), key=lambda m: (m.created_at, m.id))
    return chain, truncated