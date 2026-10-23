from app.models import DocumentChunk
from app.services.citations import extract_citations, validate_citations


def _chunk(document_id: int, chunk_index: int) -> DocumentChunk:
    """A bare DocumentChunk, not attached to a session — enough for validation."""
    return DocumentChunk(
        document_id=document_id,
        chunk_index=chunk_index,
        content="",
        embedding=None,
    )


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def test_extract_single_citation():
    answer = "The policy allows it [document_id=3, chunk_index=0]."

    citations = extract_citations(answer)

    assert len(citations) == 1
    assert citations[0].document_id == 3
    assert citations[0].chunk_index == 0
    assert citations[0].raw == "[document_id=3, chunk_index=0]"


def test_extract_multiple_citations_preserves_order():
    answer = (
        "First [document_id=1, chunk_index=0]. "
        "Second [document_id=2, chunk_index=1]."
    )

    citations = extract_citations(answer)

    assert [(c.document_id, c.chunk_index) for c in citations] == [(1, 0), (2, 1)]


def test_extract_no_citations():
    assert extract_citations("No citations here.") == []


def test_extract_malformed_is_ignored():
    answer = (
        "Bad: [document 3, chunk 0]. "
        "Also bad: [document_id=, chunk_index=0]. "
        "Good: [document_id=7, chunk_index=4]."
    )

    citations = extract_citations(answer)

    assert len(citations) == 1
    assert (citations[0].document_id, citations[0].chunk_index) == (7, 4)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_all_citations_valid():
    answer = "A [document_id=12, chunk_index=0]. B [document_id=15, chunk_index=2]."
    chunks = [_chunk(12, 0), _chunk(15, 2)]

    report = validate_citations(answer, chunks)

    assert report.all_valid
    assert len(report.valid) == 2
    assert report.invalid == []


def test_invalid_document_id():
    answer = "Claim [document_id=999, chunk_index=0]."
    chunks = [_chunk(12, 0)]

    report = validate_citations(answer, chunks)

    assert not report.all_valid
    assert len(report.invalid) == 1
    assert report.invalid[0].document_id == 999


def test_valid_document_invalid_chunk_index():
    answer = "Claim [document_id=12, chunk_index=99]."
    chunks = [_chunk(12, 0), _chunk(12, 1)]

    report = validate_citations(answer, chunks)

    assert not report.all_valid
    assert len(report.invalid) == 1
    assert report.invalid[0].chunk_index == 99


def test_no_citations_returns_empty_report():
    report = validate_citations("Plain answer, no citations.", [_chunk(1, 0)])

    assert report.valid == []
    assert report.invalid == []
    assert report.all_valid


def test_duplicate_citations_reported_individually():
    answer = "First [document_id=3, chunk_index=0]. Second [document_id=3, chunk_index=0]."
    chunks = [_chunk(3, 0)]

    report = validate_citations(answer, chunks)

    assert report.all_valid
    assert len(report.valid) == 2


def test_duplicate_invalid_citations_reported_individually():
    answer = "Fake [document_id=9, chunk_index=9]. Fake again [document_id=9, chunk_index=9]."
    chunks = [_chunk(1, 0)]

    report = validate_citations(answer, chunks)

    assert not report.all_valid
    assert len(report.invalid) == 2


def test_mixed_valid_and_invalid():
    answer = (
        "Real [document_id=3, chunk_index=0]. "
        "Fake [document_id=999, chunk_index=12]."
    )
    chunks = [_chunk(3, 0)]

    report = validate_citations(answer, chunks)

    assert len(report.valid) == 1
    assert len(report.invalid) == 1
    assert report.valid[0].document_id == 3
    assert report.invalid[0].document_id == 999


def test_empty_chunk_list():
    answer = "Claim [document_id=3, chunk_index=0]."

    report = validate_citations(answer, [])

    assert report.invalid and not report.valid