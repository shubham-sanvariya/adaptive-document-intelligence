from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base

if TYPE_CHECKING:
    from app.models.document import Document


class MemoryType(str, Enum):
    FACT = "fact"
    PREFERENCE = "preference"
    SUMMARY = "summary"


class Memory(Base):
    """A persistent memory entry.

    Lifecycle:
      - New memories are created with ``active=True`` and
        ``superseded_by=NULL``.
      - Supersession (done by the service, not the model) sets
        ``active=False`` and ``superseded_by=<new_id>`` on one or more
        old memories, and creates a new memory with ``active=True``.

    Consolidation:
      - The ``supersedes`` relationship is a list, allowing one new
        memory to consolidate multiple old ones (e.g., synthesizing a
        policy transition from two separate claims). The service must
        explicitly opt in — this is not accidental.
      - Every supersession target must be active at the time of
        supersession. This invariant (enforced by the service) guarantees
        no cycles: inactive memories are never re-targeted.
    """
    __tablename__ = "memories"
    __table_args__ = (
        # Existing: confidence range.
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_memories_confidence_range",
        ),
        # NEW: chunk_index is non-negative.
        CheckConstraint(
            "source_chunk_index IS NULL OR source_chunk_index >= 0",
            name="ck_memories_source_chunk_index_nonnegative",
        ),
        CheckConstraint(
            "(embedding IS NULL AND embedding_model IS NULL) "
            "OR (embedding IS NOT NULL AND embedding_model IS NOT NULL)",
            name="ck_memories_embedding_consistency",
        ),
        # NEW: composite index for active-memory retrieval.
        Index(
            "ix_memories_user_active_type",
            "user_id",
            "active",
            "memory_type",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    user_id: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        index=True,
    )

    memory_type: Mapped[MemoryType] = mapped_column(
        SAEnum(MemoryType, name="memory_type"),
        nullable=False,
        index=True,
    )

    content: Mapped[str] = mapped_column(Text, nullable=False)

    source_document_id: Mapped[int | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    source_chunk_index: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(768),
        nullable=True,
    )

    embedding_model: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
        index=True,
    )

    superseded_by: Mapped[int | None] = mapped_column(
        ForeignKey("memories.id", ondelete="SET NULL"),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # Self-referential relationship: points to the memory that superseded
    # this one.
    superseded_by_memory: Mapped["Memory | None"] = relationship(
        "Memory",
        remote_side="Memory.id",
        foreign_keys=[superseded_by],
        back_populates="supersedes",
    )

    # Reverse direction: the memory (or memories) this one superseded.
    # Not a strict one-to-one because supersession is not enforced as
    # 1:1 at the DB level — the service ensures it, but multiple rows
    # could theoretically reference the same superseded memory if the
    # service is bypassed. `uselist=True` (list) is safer.
    supersedes: Mapped[list["Memory"]] = relationship(
        "Memory",
        foreign_keys=[superseded_by],
        back_populates="superseded_by_memory",
    )

    # Optional convenience for the source document.
    source_document: Mapped["Document | None"] = relationship(
        foreign_keys=[source_document_id],
    )

    def __repr__(self) -> str:
        preview = self.content[:40] + ("..." if len(self.content) > 40 else "")
        return (
            f"<Memory id={self.id} type={self.memory_type.value} "
            f"active={self.active} content={preview!r}>"
        )