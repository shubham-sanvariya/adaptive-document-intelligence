from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.memory import MemoryType


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=50)

    @field_validator("query", mode="before")
    @classmethod
    def _strip_and_require_nonblank(cls, v):
        if isinstance(v, str):
            v = v.strip()
        return v


class SearchResult(BaseModel):
    document_id: int
    chunk_id: int
    chunk_index: int
    content: str
    distance: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]

class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    source: str | None = None


class DocumentResponse(BaseModel):
    id: int
    title: str
    content: str
    source: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class DocumentClaimIngestionResponse(BaseModel):
    document_id: int
    chunks_processed: int
    claims_extracted: int

class ContradictionDetectRequest(BaseModel):
    document_id: int | None = None
    include_same_document: bool = False
    max_pairs: int = Field(default=50, ge=1, le=200)
    min_confidence: float = Field(default=0.7, ge=0.0, le=1.0)

class ContradictionSourceRef(BaseModel):
    document_id: int
    chunk_index: int


class ContradictionClaimOut(BaseModel):
    claim_text: str
    document_id: int
    chunk_index: int
    confidence: float | None


class ContradictionOut(BaseModel):
    claim_a: ContradictionClaimOut
    claim_b: ContradictionClaimOut
    explanation: str
    confidence: float


class ContradictionDetectResponse(BaseModel):
    detected: bool
    contradictions: list[ContradictionOut]


class DocumentProcessingClaimsOut(BaseModel):
    chunks_processed: int
    claims_extracted: int


class DocumentProcessingMemoriesOut(BaseModel):
    candidates_extracted: int
    created: int
    duplicates: int
    superseded: int


class DocumentProcessingContradictionsOut(BaseModel):
    detected: bool
    count: int


class DocumentProcessingResponse(BaseModel):
    document_id: int
    status: str
    claims: DocumentProcessingClaimsOut
    memories: DocumentProcessingMemoriesOut
    contradictions: DocumentProcessingContradictionsOut

# ---------------------------------------------------------------------------
# List schemas
# ---------------------------------------------------------------------------

class MemoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    content: str
    memory_type: MemoryType
    confidence: float | None
    active: bool
    superseded_by: int | None
    source_document_id: int | None
    source_chunk_index: int | None
    user_id: int | None
    created_at: datetime
    updated_at: datetime


class MemoryListOut(BaseModel):
    memories: list[MemoryOut]
    skip: int
    limit: int
    returned: int


# ---------------------------------------------------------------------------
# Detail schemas (nested)
# ---------------------------------------------------------------------------

class MemorySourceDocumentOut(BaseModel):
    """Slim reference to the source document (id + title only)."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str


class MemoryReferenceOut(BaseModel):
    """Slim reference to another memory (no further nesting).

    Used for superseded_by_memory and the supersedes list so the detail
    response doesn't recursively walk the whole graph.
    """
    model_config = ConfigDict(from_attributes=True)

    id: int
    content: str
    memory_type: MemoryType
    active: bool
    created_at: datetime


# ---------------------------------------------------------------------------
# Detail schema (this is the one referenced in the endpoint)
# ---------------------------------------------------------------------------

class MemoryDetailOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    content: str
    memory_type: MemoryType
    confidence: float | None
    active: bool
    superseded_by: int | None
    superseded_by_memory: MemoryReferenceOut | None
    supersedes: list[MemoryReferenceOut]
    source_document_id: int | None
    source_chunk_index: int | None
    source_document: MemorySourceDocumentOut | None
    user_id: int | None
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# History schema
# ---------------------------------------------------------------------------

class MemoryHistoryOut(BaseModel):
    memory_id: int
    chain: list[MemoryOut]
    current: MemoryOut
    truncated: bool


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=50)

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, v):
        if isinstance(v, str):
            v = v.strip()
        return v


# ---------------------------------------------------------------------------
# Response — sources
# ---------------------------------------------------------------------------

class AskSource(BaseModel):
    document_id: int
    chunk_id: int
    chunk_index: int
    content: str


class MemorySource(BaseModel):
    memory_id: int
    content: str
    memory_type: MemoryType
    confidence: float | None
    source_document_id: int | None
    source_chunk_index: int | None


# ---------------------------------------------------------------------------
# Response — citation validation
# ---------------------------------------------------------------------------

class InvalidCitationOut(BaseModel):
    document_id: int
    chunk_index: int


class CitationValidationOut(BaseModel):
    has_citations: bool
    all_valid: bool
    invalid_citations: list[InvalidCitationOut]


class InvalidMemoryCitationOut(BaseModel):
    memory_id: int


class MemoryCitationValidationOut(BaseModel):
    has_citations: bool
    all_valid: bool
    invalid_citations: list[InvalidMemoryCitationOut]


# ---------------------------------------------------------------------------
# Response — top-level
# ---------------------------------------------------------------------------

class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[AskSource]
    memories: list[MemorySource]
    citation_validation: CitationValidationOut
    memory_citation_validation: MemoryCitationValidationOut