from itertools import combinations
from venv import logger

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.claims import ExtractedClaim
from app.services.errors import OllamaBadResponseError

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

def _generate_pairs(
    claims: list[ExtractedClaim],
    *,
    max_pairs: int = 50,
) -> list[tuple[ExtractedClaim, ExtractedClaim]]:
    """Generate all unique unordered pairs of claims.

    Returns pairs in the order produced by itertools.combinations, which
    follows the input order: (c0, c1), (c0, c2), ..., (c1, c2), ...

    Raises:
      - ValueError if the number of pairs would exceed `max_pairs`
        (this is a hard limit, not a truncation — callers should batch).
    """
    n = len(claims)
    if n < 2:
        return []

    num_pairs = n * (n - 1) // 2
    if num_pairs > max_pairs:
        raise ValueError(
            f"Pair count {num_pairs} exceeds max_pairs={max_pairs}. "
            f"Batch your input into groups with fewer claims."
        )

    return list(combinations(claims, 2))

def _validate_pair_coverage(
    findings: list[_LLMContradictionFinding],
    expected_pair_count: int,
) -> None:
    """Ensure the model returned exactly one finding per pair.

    Validates that `findings` covers every pair_index in
    ``range(expected_pair_count)`` exactly once, with no missing,
    duplicated, or out-of-range indexes.

    Raises:
      - ValueError if `expected_pair_count` is negative (caller error).
      - OllamaBadResponseError if coverage is incomplete or invalid
        (upstream response problem).
    """
    if expected_pair_count < 0:
        raise ValueError("expected_pair_count must be non-negative")

    if len(findings) != expected_pair_count:
        logger.warning(
            "Pair coverage mismatch: expected %d findings, got %d",
            expected_pair_count,
            len(findings),
        )
        raise OllamaBadResponseError(
            "Contradiction detection service returned an invalid response"
        )

    seen: set[int] = set()
    for f in findings:
        if f.pair_index < 0 or f.pair_index >= expected_pair_count:
            logger.warning(
                "Pair coverage: finding pair_index=%d outside range [0, %d)",
                f.pair_index,
                expected_pair_count,
            )
            raise OllamaBadResponseError(
                "Contradiction detection service returned an invalid response"
            )
        if f.pair_index in seen:
            logger.warning(
                "Pair coverage: duplicate pair_index=%d", f.pair_index
            )
            raise OllamaBadResponseError(
                "Contradiction detection service returned an invalid response"
            )
        seen.add(f.pair_index)