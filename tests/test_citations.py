from app.models import DocumentChunk
from app.models.document import Document
from app.models.memory import Memory, MemoryType
from app.services.citations import CITATION_RE, DOCUMENT_CITATION_RE, extract_citations, extract_memory_citations, validate_citations, validate_memory_citations
from app.services.memory_persistence import create_memory


# ===========================================================================
# Helpers
# ===========================================================================

def _make_memory(db_session, *, content: str = "A memory.") -> Memory:
    return create_memory(
        db_session,
        content=content,
        memory_type=MemoryType.FACT,
        confidence=0.9,
    )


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


def _make_document_with_chunk(db_session) -> tuple[Document, DocumentChunk]:
    doc = Document(title="Doc", content="content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    chunk = DocumentChunk(
        document_id=doc.id, chunk_index=0, content="chunk", embedding=None,
    )
    db_session.add(chunk)
    db_session.commit()
    db_session.refresh(chunk)
    return doc, chunk


# ===========================================================================
# Memory citation extraction
# ===========================================================================

def test_extract_single_memory_citation():
    citations = extract_memory_citations("Fact [memory_id=42].")
    assert len(citations) == 1
    assert citations[0].memory_id == 42
    assert citations[0].raw == "[memory_id=42]"


def test_extract_multiple_memory_citations():
    answer = "First [memory_id=1]. Second [memory_id=2]. Third [memory_id=3]."
    citations = extract_memory_citations(answer)
    assert [c.memory_id for c in citations] == [1, 2, 3]


def test_extract_memory_citations_preserves_order():
    answer = "Z [memory_id=30] A [memory_id=10] M [memory_id=20]."
    citations = extract_memory_citations(answer)
    assert [c.memory_id for c in citations] == [30, 10, 20]


def test_extract_duplicate_memory_citations_preserved():
    answer = "First [memory_id=5]. Again [memory_id=5]."
    citations = extract_memory_citations(answer)
    assert len(citations) == 2
    assert citations[0].memory_id == 5
    assert citations[1].memory_id == 5


def test_extract_malformed_memory_citations_ignored():
    answer = (
        "Bad: [memory=42]. "         # no _id
        "Bad: [memory_id=]. "        # empty
        "Bad: [memory_id=abc]. "     # non-numeric
        "Bad: [memory-id=42]. "      # hyphen
        "Good: [memory_id=7]."       # valid
    )
    citations = extract_memory_citations(answer)
    assert len(citations) == 1
    assert citations[0].memory_id == 7


def test_extract_no_memory_citations():
    assert extract_memory_citations("No citations here.") == []


def test_extract_ignores_document_citations():
    answer = "Doc [document_id=12, chunk_index=3]. Mem [memory_id=42]."
    citations = extract_memory_citations(answer)
    assert len(citations) == 1
    assert citations[0].memory_id == 42


# ===========================================================================
# Memory citation validation
# ===========================================================================

def test_validate_memory_citation_valid(db_session):
    """Scenario 1: one valid memory citation."""
    m = _make_memory(db_session)
    report = validate_memory_citations(f"Fact [memory_id={m.id}].", [m])

    assert report.all_valid
    assert len(report.valid) == 1
    assert report.valid[0].memory_id == m.id
    assert report.invalid == []


def test_validate_multiple_valid_memory_citations(db_session):
    """Scenario 2: multiple valid citations, all valid."""
    m1 = _make_memory(db_session, content="Memory 1.")
    m2 = _make_memory(db_session, content="Memory 2.")
    m3 = _make_memory(db_session, content="Memory 3.")

    answer = (
        f"Fact 1 [memory_id={m1.id}]. "
        f"Fact 2 [memory_id={m2.id}]. "
        f"Fact 3 [memory_id={m3.id}]."
    )
    report = validate_memory_citations(answer, [m1, m2, m3])

    assert report.all_valid
    assert len(report.valid) == 3
    assert report.invalid == []
    assert [c.memory_id for c in report.valid] == [m1.id, m2.id, m3.id]


def test_validate_memory_citation_unknown_id_invalid(db_session):
    """Scenario 3: citation to an ID that doesn't exist anywhere."""
    m = _make_memory(db_session)
    report = validate_memory_citations("Claim [memory_id=999999].", [m])

    assert not report.all_valid
    assert report.valid == []
    assert len(report.invalid) == 1
    assert report.invalid[0].memory_id == 999999


def test_validate_existing_but_non_retrieved_memory_invalid(db_session):
    """Scenario 4: memory exists in DB but wasn't retrieved → invalid."""
    retrieved = _make_memory(db_session, content="Retrieved.")
    not_retrieved = _make_memory(db_session, content="Not retrieved.")

    report = validate_memory_citations(
        f"Claim [memory_id={not_retrieved.id}].",
        [retrieved],
    )

    assert not report.all_valid
    assert len(report.invalid) == 1
    assert report.invalid[0].memory_id == not_retrieved.id


def test_validate_duplicate_memory_citations_individually(db_session):
    """Scenario 5a: duplicate valid citations → both preserved."""
    m = _make_memory(db_session)
    answer = f"First [memory_id={m.id}]. Again [memory_id={m.id}]."
    report = validate_memory_citations(answer, [m])

    assert report.all_valid
    assert len(report.valid) == 2


def test_validate_duplicate_invalid_memory_citations_individually(db_session):
    """Scenario 5b: duplicate invalid citations → both preserved."""
    m = _make_memory(db_session)
    answer = "Bad [memory_id=999]. Bad [memory_id=999]."
    report = validate_memory_citations(answer, [m])

    assert not report.all_valid
    assert len(report.invalid) == 2


def test_validate_mixed_valid_and_invalid_memory_citations(db_session):
    m = _make_memory(db_session)
    answer = f"Good [memory_id={m.id}]. Bad [memory_id=999]."
    report = validate_memory_citations(answer, [m])

    assert len(report.valid) == 1
    assert len(report.invalid) == 1
    assert report.valid[0].memory_id == m.id
    assert report.invalid[0].memory_id == 999


def test_validate_empty_answer_returns_empty_report(db_session):
    """Scenario 7: empty answer → empty report."""
    m = _make_memory(db_session)
    report = validate_memory_citations("Plain answer, no citations.", [m])

    assert report.valid == []
    assert report.invalid == []
    assert report.all_valid


def test_validate_no_retrieved_memories_means_all_invalid(db_session):
    """Scenario 8: empty retrieved list → all citations invalid."""
    report = validate_memory_citations("Claim [memory_id=42].", [])

    assert report.valid == []
    assert len(report.invalid) == 1
    assert not report.all_valid


def test_validate_memory_citations_multi_digit_ids(db_session):
    m = _make_memory(db_session)
    report = validate_memory_citations(f"Fact [memory_id={m.id}].", [m])

    assert report.all_valid
    assert report.valid[0].memory_id == m.id


# ===========================================================================
# Mixed citation extraction (document + memory together)
# ===========================================================================

def test_extract_citations_ignores_memory_citations():
    answer = "Doc [document_id=12, chunk_index=3]. Mem [memory_id=42]."
    doc_citations = extract_citations(answer)
    assert len(doc_citations) == 1
    assert doc_citations[0].document_id == 12
    assert doc_citations[0].chunk_index == 3


def test_extract_memory_citations_ignores_document_citations():
    answer = "Doc [document_id=12, chunk_index=3]. Mem [memory_id=42]."
    mem_citations = extract_memory_citations(answer)
    assert len(mem_citations) == 1
    assert mem_citations[0].memory_id == 42


# ===========================================================================
# Backward compatibility — document citation tests unchanged
# ===========================================================================

def test_document_citations_still_work(db_session):
    doc, chunk = _make_document_with_chunk(db_session)
    answer = f"Fact [document_id={doc.id}, chunk_index=0]."
    report = validate_citations(answer, [chunk])

    assert report.all_valid
    assert len(report.valid) == 1


def test_citation_re_alias_still_exists():
    assert CITATION_RE is DOCUMENT_CITATION_RE