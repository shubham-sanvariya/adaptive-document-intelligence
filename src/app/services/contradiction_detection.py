from pydantic import BaseModel, ConfigDict, Field, field_validator

class _LLMContradictionFinding(BaseModel):
    """The model's assessment of ONE claim pair."""
    model_config = ConfigDict(extra="forbid")

    pair_index: int = Field(ge=0)
    contradicts: bool
    explanation: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("explanation", mode="before")
    @classmethod
    def _strip_explanation(cls, v):
        if isinstance(v, str):
            v = v.strip()
        return v


class _LLMContradictionResponse(BaseModel):
    """The model's full output for a batch of pairs."""
    model_config = ConfigDict(extra="forbid")

    findings: list[_LLMContradictionFinding]