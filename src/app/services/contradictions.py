from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.services.claims import ExtractedClaim


class Contradiction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_a: ExtractedClaim
    claim_b: ExtractedClaim
    explanation: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("explanation", mode="before")
    @classmethod
    def _strip_explanation(cls, v):
        if isinstance(v, str):
            v = v.strip()
        return v

    @model_validator(mode="after")
    def _reject_self_contradiction(self) -> "Contradiction":
        a, b = self.claim_a, self.claim_b
        if (
            a.document_id == b.document_id
            and a.chunk_index == b.chunk_index
            and a.claim_text == b.claim_text
        ):
            raise ValueError(
                "a claim cannot contradict itself: claim_a and claim_b refer "
                "to the same document_id, chunk_index, and claim_text"
            )
        return self