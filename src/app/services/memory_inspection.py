import logging

from sqlalchemy.orm import Session

from app.models.memory import Memory


logger = logging.getLogger(__name__)


def get_memory_by_id(db: Session, memory_id: int) -> Memory | None:
    """Fetch a memory by ID, including inactive (superseded) ones."""
    return db.get(Memory, memory_id)


def select_current_memory(chain: list[Memory]) -> tuple[Memory, bool]:
    """Select the current (tip) memory from a chain.

    Returns (current, used_fallback).

    Under normal invariants, exactly one memory in the chain has
    superseded_by = None. For corrupt chains (cycles with zero tips) or
    (unreachable through the current walk) multiple tips, fall back to
    the latest created memory and set used_fallback=True.
    """
    candidates = [m for m in chain if m.superseded_by is None]
    if len(candidates) == 1:
        return candidates[0], False
    return max(chain, key=lambda m: (m.created_at, m.id)), True


def get_memory_history(
    db: Session,
    memory: Memory,
    *,
    max_depth: int = 50,
) -> tuple[list[Memory], bool]:
    """Return the supersession chain of `memory`, ordered by created_at.

    Returns (chain, truncated). truncated is True if the walk hit
    max_depth or encountered a cycle in either direction — the returned
    chain is incomplete.

    Raises:
      - ValueError if max_depth < 1.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError("max_depth must be a positive integer")

    collected: dict[int, Memory] = {memory.id: memory}
    truncated = False

    # Walk backward via supersedes.
    to_visit = list(memory.supersedes)
    depth = 0
    while to_visit:
        if depth >= max_depth:
            truncated = True
            break
        next_batch = []
        for pred in to_visit:
            if pred.id in collected:
                logger.warning(
                    "Cycle detected in supersession chain during backward "
                    "walk: memory %d already visited", pred.id,
                )
                truncated = True
                continue
            collected[pred.id] = pred
            next_batch.extend(pred.supersedes)
        to_visit = next_batch
        depth += 1

    # Walk forward via superseded_by_memory.
    current = memory
    depth = 0
    while current.superseded_by_memory is not None:
        if depth >= max_depth:
            truncated = True
            break
        next_mem = current.superseded_by_memory
        if next_mem.id in collected:
            logger.warning(
                "Cycle detected in supersession chain during forward "
                "walk: memory %d already visited", next_mem.id,
            )
            truncated = True
            break
        collected[next_mem.id] = next_mem
        current = next_mem
        depth += 1

    chain = sorted(collected.values(), key=lambda m: (m.created_at, m.id))
    return chain, truncated