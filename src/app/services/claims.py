from pydantic import BaseModel, Field, field_validator


class ExtractedClaim(BaseModel):
    claim_text: str = Field(min_length=1)
    document_id: int = Field(gt=0)
    chunk_index: int = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("claim_text", mode="before")
    @classmethod
    def _strip_claim_text(cls, v):
        if isinstance(v, str):
            v = v.strip()
        return v