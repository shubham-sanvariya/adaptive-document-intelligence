import logging
import math

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.models.memory import Memory
from app.services.memory_consolidation import (
    MemoryConsolidationDecision,
    MemoryRelation,
    classify_memory_relationships,
)
from app.services.memory_deduplication import find_similar_memories
from app.services.memory_persistence import supersede_memory

logger = logging.getLogger(__name__)


class MemoryConsolidationResult(BaseModel):
    """Summary of a consolidation pass on a new memory."""

    model_config = {"arbitrary_types_allowed": True}

    memory: Memory
    duplicate: bool
    superseded_memory_ids: list[int]
    has_contradictions: bool
    contradiction_count: int


def _partition_decisions(
    decisions: list[MemoryConsolidationDecision],
    *,
    min_update_confidence: float,
    min_duplicate_confidence: float,
) -> tuple[bool, list[int], list[MemoryConsolidationDecision]]:
    """Partition decisions into (is_duplicate, update_indices, contradictions).

    DUPLICATE requires confidence >= min_duplicate_confidence; a
    low-confidence DUPLICATE is ignored (treated as no action — the new
    memory stays active, but no candidate is superseded either).
    UPDATE requires confidence >= min_update_confidence; below that,
    the decision is logged and treated as complementary (both preserved).
    """
    duplicate_found = False
    update_indices: list[int] = []
    contradictions: list[MemoryConsolidationDecision] = []

    for d in decisions:
        if d.relation == MemoryRelation.DUPLICATE:
            if d.confidence >= min_duplicate_confidence:
                duplicate_found = True
            else:
                logger.info(
                    "Memory consolidation: low-confidence DUPLICATE "
                    "(candidate_index=%d, confidence=%.3f, threshold=%.3f); "
                    "ignoring",
                    d.candidate_index,
                    d.confidence,
                    min_duplicate_confidence,
                )
        elif d.relation == MemoryRelation.UPDATE:
            if d.confidence >= min_update_confidence:
                update_indices.append(d.candidate_index)
            else:
                logger.info(
                    "Memory consolidation: low-confidence UPDATE "
                    "(candidate_index=%d, confidence=%.3f, threshold=%.3f); "
                    "treating as complementary",
                    d.candidate_index,
                    d.confidence,
                    min_update_confidence,
                )
        elif d.relation == MemoryRelation.CONTRADICTION:
            contradictions.append(d)

    return duplicate_found, update_indices, contradictions


def _validate_new_memory(memory: Memory) -> None:
    """Validate preconditions on the new memory."""
    if memory.id is None:
        raise ValueError(
            "new_memory must be flushed (have an id) before consolidation"
        )
    if not memory.active:
        raise ValueError(
            f"new_memory {memory.id} is inactive; "
            f"consolidation requires an active memory"
        )
    if memory.embedding is None:
        raise ValueError(
            f"new_memory {memory.id} has no embedding; "
            f"embed it before consolidation"
        )
    if memory.embedding_model is None:
        raise ValueError(
            f"new_memory {memory.id} has no embedding_model; "
            f"embed it before consolidation"
        )


def _validate_confidence_threshold(name: str, value: float) -> None:
    """Validate a confidence threshold: finite, non-boolean, in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0")


def consolidate_memory(
    db: Session,
    new_memory: Memory,
    *,
    max_candidates: int = 5,
    max_distance: float | None = 0.15,
    min_update_confidence: float = 0.85,
    min_duplicate_confidence: float = 0.90,
    model: str | None = None,
) -> MemoryConsolidationResult:
    """Consolidate a newly created memory against similar existing memories.

    Pipeline:
      1. Validate preconditions and thresholds.
      2. Retrieve similar active memories (same user, same embedding model).
      3. If none, return early (no action).
      4. Classify relationships via the LLM.
      5. Apply policy:
         - Any high-confidence DUPLICATE -> deactivate `new_memory`;
           skip UPDATE supersessions entirely.
         - Otherwise, supersede each candidate whose UPDATE decision
           meets ``min_update_confidence``.
         - Preserve candidates marked COMPLEMENTARY, CONTRADICTION, or
           UNRELATED.
      6. Return a summary of the actions taken.

    The `new_memory` must already exist, be embedded, and be active.
    Caller owns the transaction; this function does not commit or roll
    back. If any persistence operation fails, the exception propagates.

    Raises:
      - ValueError on invalid ``new_memory`` state, invalid
        ``min_update_confidence`` or ``min_duplicate_confidence``, or
        invalid ``max_candidates``.
      - All exceptions from ``find_similar_memories`` and
        ``classify_memory_relationships`` — no actions are applied if
        classification fails.
      - Exceptions from ``supersede_memory`` — some supersessions may
        have flushed before the failure; caller rolls back.
    """
    # Preconditions.
    _validate_new_memory(new_memory)
    _validate_confidence_threshold(
        "min_update_confidence", min_update_confidence
    )
    _validate_confidence_threshold(
        "min_duplicate_confidence", min_duplicate_confidence
    )
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")

    candidates = find_similar_memories(
        db,
        new_memory,
        max_distance=max_distance,
        limit=max_candidates,
    )

    if not candidates:
        return MemoryConsolidationResult(
            memory=new_memory,
            duplicate=False,
            superseded_memory_ids=[],
            has_contradictions=False,
            contradiction_count=0,
        )

    candidate_memories = [m for m, _ in candidates]

    decisions = classify_memory_relationships(
        new_memory, candidate_memories, model=model
    )

    duplicate_found, update_indices, contradictions = _partition_decisions(
        decisions,
        min_update_confidence=min_update_confidence,
        min_duplicate_confidence=min_duplicate_confidence,
    )

    # DUPLICATE takes precedence: deactivate the new memory and skip all
    # UPDATE supersessions. Otherwise we could deactivate the new memory
    # while simultaneously using it to supersede others.
    if duplicate_found:
        new_memory.active = False
        db.flush()

        return MemoryConsolidationResult(
            memory=new_memory,
            duplicate=True,
            superseded_memory_ids=[],
            has_contradictions=len(contradictions) > 0,
            contradiction_count=len(contradictions),
        )

    # Apply UPDATE supersessions.
    superseded_ids: list[int] = []
    for idx in update_indices:
        candidate = candidate_memories[idx]
        supersede_memory(
            db,
            old_memory_id=candidate.id,
            new_memory_id=new_memory.id,
        )
        superseded_ids.append(candidate.id)

    return MemoryConsolidationResult(
        memory=new_memory,
        duplicate=False,
        superseded_memory_ids=superseded_ids,
        has_contradictions=len(contradictions) > 0,
        contradiction_count=len(contradictions),
    )