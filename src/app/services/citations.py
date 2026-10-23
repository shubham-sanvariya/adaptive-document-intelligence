import re
from dataclasses import dataclass

from app.models.document_chunk import DocumentChunk


CITATION_RE = re.compile(
    r"\[document_id=(\d+),\s*chunk_index=(\d+)\]"
)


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

    Preserves order of appearance and does not dedupe.
    Malformed sequences are simply not matched.
    """
    return [
        Citation(
            document_id=int(m.group(1)),
            chunk_index=int(m.group(2)),
            raw=m.group(0),
        )
        for m in CITATION_RE.finditer(text)
    ]


def validate_citations(
    answer: str,
    chunks: list[DocumentChunk],
) -> CitationReport:
    """Compare citations in `answer` against the retrieved chunks.

    A citation is valid if it matches the (document_id, chunk_index)
    of one of the retrieved chunks. Duplicates in the answer are
    reported individually (each occurrence is validated).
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