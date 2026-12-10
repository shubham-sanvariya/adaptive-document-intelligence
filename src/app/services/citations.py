import re
from dataclasses import dataclass

from app.models.document_chunk import DocumentChunk
from app.models.memory import Memory


# ===========================================================================
# Document citations (unchanged)
# ===========================================================================

DOCUMENT_CITATION_RE = re.compile(
    r"\[document_id=(\d+),\s*chunk_index=(\d+)\]"
)
# Backward-compatible alias for the historical name.
CITATION_RE = DOCUMENT_CITATION_RE


@dataclass(frozen=True)
class Citation:
    document_id: int
    chunk_index: int
    raw: str

    @property
    def key(self) -> tuple[int, int]:
        return (self.document_id, self.chunk_index)


@dataclass
class CitationReport:
    valid: list[Citation]
    invalid: list[Citation]

    @property
    def all_valid(self) -> bool:
        return not self.invalid


def extract_citations(text: str) -> list[Citation]:
    """Find all [document_id=X, chunk_index=Y] citations in `text`.

    Preserves order of appearance; no dedupe. Malformed sequences
    aren't matched.
    """
    return [
        Citation(
            document_id=int(m.group(1)),
            chunk_index=int(m.group(2)),
            raw=m.group(0),
        )
        for m in DOCUMENT_CITATION_RE.finditer(text)
    ]


def validate_citations(
    answer: str,
    chunks: list[DocumentChunk],
) -> CitationReport:
    """Compare document citations in `answer` against the retrieved chunks.

    A citation is valid if it matches the (document_id, chunk_index) of
    one of the retrieved chunks. Chunks not in the retrieved set (even
    if they exist in the DB) don't count.
    """
    retrieved_keys = {(c.document_id, c.chunk_index) for c in chunks}

    valid: list[Citation] = []
    invalid: list[Citation] = []
    for cite in extract_citations(answer):
        if cite.key in retrieved_keys:
            valid.append(cite)
        else:
            invalid.append(cite)

    return CitationReport(valid=valid, invalid=invalid)


# ===========================================================================
# Memory citations (new)
# ===========================================================================

MEMORY_CITATION_RE = re.compile(r"\[memory_id=(\d+)\]")


@dataclass(frozen=True)
class MemoryCitation:
    memory_id: int
    raw: str

    @property
    def key(self) -> int:
        return self.memory_id


@dataclass
class MemoryCitationReport:
    valid: list[MemoryCitation]
    invalid: list[MemoryCitation]

    @property
    def all_valid(self) -> bool:
        return not self.invalid


def extract_memory_citations(text: str) -> list[MemoryCitation]:
    """Find all [memory_id=N] citations in `text`.

    Preserves order of appearance; no dedupe. Malformed sequences
    (e.g. [memory=42], [memory_id=], [memory_id=abc]) aren't matched.
    """
    return [
        MemoryCitation(
            memory_id=int(m.group(1)),
            raw=m.group(0),
        )
        for m in MEMORY_CITATION_RE.finditer(text)
    ]


def validate_memory_citations(
    answer: str,
    memories: list[Memory],
) -> MemoryCitationReport:
    """Compare memory citations in `answer` against the retrieved memories.

    A citation is valid if its memory_id matches the id of one of the
    retrieved memories. Memories in the DB but not retrieved for this
    answer don't count — the model must cite from what it was given.
    """
    retrieved_ids = {m.id for m in memories}

    valid: list[MemoryCitation] = []
    invalid: list[MemoryCitation] = []
    for cite in extract_memory_citations(answer):
        if cite.key in retrieved_ids:
            valid.append(cite)
        else:
            invalid.append(cite)

    return MemoryCitationReport(valid=valid, invalid=invalid)