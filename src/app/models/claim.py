from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base

if TYPE_CHECKING:
    from app.models.document_chunk import DocumentChunk


class Claim(Base):
    __tablename__ = "claims"
    __table_args__ = (
        UniqueConstraint(
            "chunk_id",
            "claim_hash",
            name="uq_claims_chunk_id_claim_hash",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_claims_confidence_range",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("document_chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    claim_text: Mapped[str] = mapped_column(Text, nullable=False)

    claim_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    extracted_by_model: Mapped[str] = mapped_column(String(100), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    chunk: Mapped["DocumentChunk"] = relationship(back_populates="claims")

    def __repr__(self) -> str:
        preview = self.claim_text[:40] + ("..." if len(self.claim_text) > 40 else "")
        return (
            f"<Claim id={self.id} chunk_id={self.chunk_id} "
            f"text={preview!r}>"
        )