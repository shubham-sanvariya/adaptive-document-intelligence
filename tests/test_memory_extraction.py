import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from app.core.config import settings

from app.models.document import Document
from app.models.memory import Memory, MemoryType
from app.services.claims import ExtractedClaim
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError
from app.services.memory_extraction import (
    _LLMMemoryCandidate,
    extract_memories_for_claims,
    extract_memory_candidates,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_document(db_session, title: str = "Doc") -> Document:
    doc = Document(title=title, content="content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc

def _claim(text: str = "Fact.", document_id: int = 1, chunk_index: int = 0) -> ExtractedClaim:
    return ExtractedClaim(
        claim_text=text,
        document_id=document_id,
        chunk_index=chunk_index,
        confidence=0.9,
    )


def _mock_chat_response(content: str) -> MagicMock:
    return MagicMock(
        spec=httpx.Response,
        raise_for_status=MagicMock(return_value=None),
        json=MagicMock(return_value={
            "message": {"role": "assistant", "content": content}
        }),
    )


def _response_json(*candidates: dict) -> str:
    return json.dumps({"memories": list(candidates)})


# ---------------------------------------------------------------------------
# Empty input — no LLM call
# ---------------------------------------------------------------------------

def test_empty_claims_returns_empty_without_llm_call():
    with patch(
        "app.services.memory_extraction.httpx.post",
    ) as mock_post:
        result = extract_memory_candidates([])

    assert result == []
    mock_post.assert_not_called()


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------

def test_single_memory_candidate():
    claims = [_claim("The project uses PostgreSQL.")]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "fact",
        "content": "The project uses PostgreSQL.",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        candidates = extract_memory_candidates(claims)

    assert len(candidates) == 1
    c = candidates[0]
    assert c.claim_index == 0
    assert c.memory_type == MemoryType.FACT
    assert c.content == "The project uses PostgreSQL."
    assert c.confidence == 0.9


def test_multiple_memory_candidates():
    claims = [
        _claim("The project uses PostgreSQL."),
        _claim("It rained today."),   # not worth remembering
        _claim("User prefers concise answers."),
    ]

    response = _response_json(
        {"claim_index": 0, "memory_type": "fact", "content": "Uses PostgreSQL.", "confidence": 0.9},
        {"claim_index": 2, "memory_type": "preference", "content": "Prefers concise answers.", "confidence": 0.8},
    )

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        candidates = extract_memory_candidates(claims)

    assert len(candidates) == 2
    assert candidates[0].claim_index == 0
    assert candidates[1].claim_index == 2
    assert candidates[1].memory_type == MemoryType.PREFERENCE


def test_empty_selection_returns_empty():
    claims = [_claim("Not worth remembering.")]

    response = _response_json()   # {"memories": []}

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        candidates = extract_memory_candidates(claims)

    assert candidates == []


def test_confidence_optional():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "summary",
        "content": "A summary.",
        # no confidence
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        candidates = extract_memory_candidates(claims)

    assert len(candidates) == 1
    assert candidates[0].confidence is None


# ---------------------------------------------------------------------------
# Index / duplicate validation
# ---------------------------------------------------------------------------

def test_claim_index_out_of_range_raises():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 5,
        "memory_type": "fact",
        "content": "x",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_duplicate_claim_index_raises():
    claims = [_claim("A."), _claim("B.")]

    response = _response_json(
        {"claim_index": 0, "memory_type": "fact", "content": "x", "confidence": 0.9},
        {"claim_index": 0, "memory_type": "preference", "content": "y", "confidence": 0.9},
    )

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


# ---------------------------------------------------------------------------
# Schema violations
# ---------------------------------------------------------------------------

def test_invalid_memory_type_raises():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "opinion",   # not a MemoryType
        "content": "x",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_empty_content_raises():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "fact",
        "content": "",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_invalid_confidence_raises():
    claims = [_claim()]

    response = _response_json({
        "claim_index": 0,
        "memory_type": "fact",
        "content": "x",
        "confidence": 1.5,   # > 1.0
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_extra_field_raises():
    claims = [_claim()]

    response = json.dumps({
        "memories": [{
            "claim_index": 0,
            "memory_type": "fact",
            "content": "x",
            "confidence": 0.9,
            "extra_field": "rejected",
        }]
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


# ---------------------------------------------------------------------------
# Malformed responses
# ---------------------------------------------------------------------------

def test_malformed_json_raises():
    claims = [_claim()]

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response("not json at all"),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_missing_memories_key_raises():
    claims = [_claim()]

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response('{"other": "shape"}'),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


# ---------------------------------------------------------------------------
# Transport failures
# ---------------------------------------------------------------------------

def test_ollama_unavailable_raises():
    claims = [_claim()]

    with patch(
        "app.services.memory_extraction.httpx.post",
        side_effect=httpx.ConnectError("refused"),
    ):
        with pytest.raises(OllamaUnavailableError):
            extract_memory_candidates(claims)


def test_http_error_raises_unavailable():
    claims = [_claim()]

    bad = MagicMock(spec=httpx.Response)
    bad.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500", request=httpx.Request("POST", "http://x"), response=bad,
    )

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=bad,
    ):
        with pytest.raises(OllamaUnavailableError):
            extract_memory_candidates(claims)


# ---------------------------------------------------------------------------
# Prompt content — verify the LLM was given the right instruction
# ---------------------------------------------------------------------------

def test_prompt_includes_claim_indexes_and_text():
    claims = [
        _claim("First claim."),
        _claim("Second claim."),
    ]

    response = _response_json()   # empty selection
    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims)

    # Inspect the messages payload.
    _, kwargs = mock_post.call_args
    messages = kwargs["json"]["messages"]
    user_content = messages[1]["content"]
    assert "[claim_index=0] First claim." in user_content
    assert "[claim_index=1] Second claim." in user_content


def test_prompt_does_not_leak_source_identifiers():
    claims = [_claim("A claim.", document_id=42, chunk_index=7)]

    response = _response_json()
    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims)

    _, kwargs = mock_post.call_args
    user_content = kwargs["json"]["messages"][1]["content"]
    assert "document_id" not in user_content
    assert "chunk_index" not in user_content
    assert "42" not in user_content
    assert "7" not in user_content


def test_prompt_requests_json_format():
    claims = [_claim()]

    response = _response_json()
    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims)

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["format"] == "json"
    assert kwargs["json"]["stream"] is False

def test_model_parameter_forwarded_to_payload():
    """When a model is explicitly passed, it must appear in the Ollama payload."""
    claims = [_claim()]
    response = _response_json()

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims, model="custom-model:latest")

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == "custom-model:latest"


def test_model_defaults_to_settings_when_not_provided():
    """When no model is passed, settings.GENERATION_MODEL is used."""
    from app.core.config import settings
    claims = [_claim()]
    response = _response_json()

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ) as mock_post:
        extract_memory_candidates(claims)

    _, kwargs = mock_post.call_args
    assert kwargs["json"]["model"] == settings.GENERATION_MODEL


def test_invalid_claim_type_rejected():
    """Passing non-ExtractedClaim items raises ValueError with a clear message."""
    with pytest.raises(ValueError, match="must be ExtractedClaim"):
        extract_memory_candidates(["not a claim"])   # type: ignore[list-item]


def test_invalid_claim_type_second_item_rejected():
    """The error message identifies which item is invalid."""
    claims = [_claim("Valid."), "invalid"]   # type: ignore[list-item]
    with pytest.raises(ValueError, match="claims\\[1\\]"):
        extract_memory_candidates(claims)


def test_whitespace_only_content_raises():
    """Whitespace-only content is rejected (not just empty string)."""
    claims = [_claim()]
    response = _response_json({
        "claim_index": 0,
        "memory_type": "fact",
        "content": "   \n\t ",
        "confidence": 0.9,
    })

    with patch(
        "app.services.memory_extraction.httpx.post",
        return_value=_mock_chat_response(response),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memory_candidates(claims)


def test_prompt_enforces_single_claim_per_memory():
    """The prompt must explicitly require one source claim per memory."""
    from app.services.memory_extraction import _MEMORY_EXTRACTION_PROMPT

    lowered = " ".join(_MEMORY_EXTRACTION_PROMPT.lower().split())
    assert "exactly one" in lowered
    assert "do not combine" in lowered

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cand(claim_index: int, content: str = "Memory content.", memory_type=MemoryType.FACT, confidence: float | None = 0.9) -> _LLMMemoryCandidate:
    return _LLMMemoryCandidate(
        claim_index=claim_index,
        memory_type=memory_type,
        content=content,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# 1. One candidate → one memory
# ---------------------------------------------------------------------------

def test_one_candidate_one_memory(db_session):
    doc = _make_document(db_session)

    claim = ExtractedClaim(
        claim_text="The project uses PostgreSQL.",
        document_id=doc.id,
        chunk_index=2,
        confidence=0.9,
    )

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0, "PostgreSQL is used.", confidence=0.9)],
    ):
        memories = extract_memories_for_claims(db_session, [claim])

    assert len(memories) == 1
    m = memories[0]
    assert m.id is not None
    assert m.content == "PostgreSQL is used."
    assert m.memory_type == MemoryType.FACT
    assert m.confidence == 0.9
    assert m.active is True
    assert m.superseded_by is None
    assert m.source_document_id == doc.id

# ---------------------------------------------------------------------------
# 2. Multiple candidates → multiple memories
# ---------------------------------------------------------------------------

def test_multiple_candidates_multiple_memories(db_session):
    doc_a = _make_document(db_session, title="A")
    doc_b = _make_document(db_session, title="B")
    doc_c = _make_document(db_session, title="C")

    claims = [
        ExtractedClaim(claim_text="A.", document_id=doc_a.id, chunk_index=0, confidence=0.9),
        ExtractedClaim(claim_text="B.", document_id=doc_b.id, chunk_index=1, confidence=0.8),
        ExtractedClaim(claim_text="C.", document_id=doc_c.id, chunk_index=2, confidence=0.7),
    ]

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[
            _cand(0, "Memory A."),
            _cand(2, "Memory C."),
        ],
    ):
        memories = extract_memories_for_claims(db_session, claims)

    assert len(memories) == 2
    assert [m.content for m in memories] == ["Memory A.", "Memory C."]
# ---------------------------------------------------------------------------
# 3. Correct source mapping
# ---------------------------------------------------------------------------

def test_source_mapping_correct(db_session):
    doc_a = _make_document(db_session, title="A")
    doc_b = _make_document(db_session, title="B")
    doc_c = _make_document(db_session, title="C")

    claims = [
        ExtractedClaim(claim_text="A.", document_id=doc_a.id, chunk_index=0, confidence=0.9),
        ExtractedClaim(claim_text="B.", document_id=doc_b.id, chunk_index=5, confidence=0.9),
        ExtractedClaim(claim_text="C.", document_id=doc_c.id, chunk_index=3, confidence=0.9),
    ]

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[
            _cand(2, "Memory from C."),
            _cand(0, "Memory from A."),
        ],
    ):
        memories = extract_memories_for_claims(db_session, claims)

    assert len(memories) == 2
    assert memories[0].source_document_id == doc_c.id
    assert memories[0].source_chunk_index == 3
    assert memories[1].source_document_id == doc_a.id
    assert memories[1].source_chunk_index == 0

# ---------------------------------------------------------------------------
# 4. Correct user ownership
# ---------------------------------------------------------------------------

def test_user_id_attached(db_session):
    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="A.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0)],
    ):
        memories = extract_memories_for_claims(db_session, [claim], user_id=42)

    assert len(memories) == 1
    assert memories[0].user_id == 42


def test_user_id_none_is_default(db_session):
    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="A.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0)],
    ):
        memories = extract_memories_for_claims(db_session, [claim])

    assert memories[0].user_id is None


# ---------------------------------------------------------------------------
# 5. Empty candidates → no memories
# ---------------------------------------------------------------------------

def test_empty_candidates_no_memories(db_session):
    claim = ExtractedClaim(claim_text="Not worth remembering.", document_id=1, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[],
    ):
        memories = extract_memories_for_claims(db_session, [claim])

    assert memories == []
    # No rows inserted.
    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []


def test_empty_claims_short_circuits(db_session):
    """Empty claims → extract_memory_candidates returns []; nothing happens."""
    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[],
    ) as mock_extract:
        memories = extract_memories_for_claims(db_session, [])

    assert memories == []
    mock_extract.assert_called_once_with([], model=None)


# ---------------------------------------------------------------------------
# 6. LLM failure → no memories created
# ---------------------------------------------------------------------------

def test_llm_failure_no_memories(db_session):
    claim = ExtractedClaim(claim_text="A.", document_id=1, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        side_effect=OllamaUnavailableError("down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            extract_memories_for_claims(db_session, [claim])

    # No memory rows created.
    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []


def test_llm_bad_response_no_memories(db_session):
    claim = ExtractedClaim(claim_text="A.", document_id=1, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        side_effect=OllamaBadResponseError("garbage"),
    ):
        with pytest.raises(OllamaBadResponseError):
            extract_memories_for_claims(db_session, [claim])

    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []


# ---------------------------------------------------------------------------
# 7. DB failure during second memory → caller rolls back everything
# ---------------------------------------------------------------------------

def test_persistence_failure_allows_rollback(db_session):
    doc_a = _make_document(db_session, title="A")
    doc_b = _make_document(db_session, title="B")
    doc_c = _make_document(db_session, title="C")

    claims = [
        ExtractedClaim(claim_text="A.", document_id=doc_a.id, chunk_index=0, confidence=0.9),
        ExtractedClaim(claim_text="B.", document_id=doc_b.id, chunk_index=1, confidence=0.9),
        ExtractedClaim(claim_text="C.", document_id=doc_c.id, chunk_index=2, confidence=0.9),
    ]

    call_count = {"n": 0}
    real_create_memory = __import__(
        "app.services.memory_extraction", fromlist=["create_memory"]
    ).create_memory

    def flaky_create_memory(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("DB failure on second memory")
        return real_create_memory(*args, **kwargs)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0), _cand(1), _cand(2)],
    ), patch(
        "app.services.memory_extraction.create_memory",
        side_effect=flaky_create_memory,
    ):
        with pytest.raises(RuntimeError):
            extract_memories_for_claims(db_session, claims)

    db_session.rollback()

    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []

# ---------------------------------------------------------------------------
# 8. No commit inside the function
# ---------------------------------------------------------------------------

def test_does_not_commit(db_session):
    doc_a = _make_document(db_session, title="A")
    doc_b = _make_document(db_session, title="B")

    claims = [
        ExtractedClaim(claim_text="A.", document_id=doc_a.id, chunk_index=0, confidence=0.9),
        ExtractedClaim(claim_text="B.", document_id=doc_b.id, chunk_index=1, confidence=0.9),
    ]

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0), _cand(1)],
    ):
        memories = extract_memories_for_claims(db_session, claims)

    assert len(memories) == 2
    assert all(m.id is not None for m in memories)

    db_session.rollback()

    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []


def test_does_not_commit_verified_with_fresh_session(db_session, test_engine):
    from sqlalchemy.orm import Session

    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="A.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0)],
    ):
        memories = extract_memories_for_claims(db_session, [claim])

    memory_id = memories[0].id

    db_session.rollback()

    with Session(bind=test_engine) as fresh:
        assert fresh.get(Memory, memory_id) is None

# ===========================================================================
# Integration with embedding
# ===========================================================================

def test_single_memory_gets_embedding(db_session):
    """One extracted memory receives one embedding."""
    doc = _make_document(db_session)
    claim = ExtractedClaim(
        claim_text="The project uses PostgreSQL.",
        document_id=doc.id,
        chunk_index=0,
        confidence=0.9,
    )

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0, "PostgreSQL is used.")],
    ), patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=[0.1] * 768,
    ) as mock_embed:
        memories = extract_memories_for_claims(db_session, [claim])

    assert len(memories) == 1
    m = memories[0]
    assert m.embedding is not None
    assert len(m.embedding) == 768
    assert m.embedding_model is not None
    mock_embed.assert_called_once()


def test_multiple_memories_all_get_embeddings(db_session):
    """Every returned memory is embedded and has an embedding_model."""
    doc = _make_document(db_session)
    claims = [
        ExtractedClaim(claim_text=f"C{i}.", document_id=doc.id, chunk_index=0, confidence=0.9)
        for i in range(3)
    ]

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0, "M0."), _cand(1, "M1."), _cand(2, "M2.")],
    ), patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=[0.1] * 768,
    ) as mock_embed:
        memories = extract_memories_for_claims(db_session, claims)

    assert len(memories) == 3
    assert mock_embed.call_count == 3
    for m in memories:
        # Every memory has an embedding and a model name.
        assert m.embedding is not None
        assert len(m.embedding) == 768
        assert m.embedding_model is not None


def test_custom_embedding_model_stored(db_session):
    """embedding_model is passed to embed_memories and stored on the memory."""
    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="C.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0, "M.")],
    ), patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=[0.1] * 768,
    ) as mock_embed:
        memories = extract_memories_for_claims(
            db_session, [claim], embedding_model="custom-embed:v1"
        )

    assert memories[0].embedding_model == "custom-embed:v1"
    assert mock_embed.call_args.kwargs["model"] == "custom-embed:v1"


def test_generation_and_embedding_models_independent(db_session):
    """The two model parameters are independently forwarded."""
    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="C.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0, "M.")],
    ) as mock_extract, patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=[0.1] * 768,
    ) as mock_embed:
        memories = extract_memories_for_claims(
            db_session,
            [claim],
            model="extraction-model:v1",
            embedding_model="embed-model:v2",
        )

    # Extraction used the extraction model.
    assert mock_extract.call_args.kwargs["model"] == "extraction-model:v1"
    # Embedding used the embedding model.
    assert mock_embed.call_args.kwargs["model"] == "embed-model:v2"
    # The memory records the embedding model (not the extraction model).
    assert memories[0].embedding_model == "embed-model:v2"


def test_empty_candidates_produce_no_embedding_calls(db_session):
    """If extraction returns [], embed_memories is never called."""
    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="C.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[],
    ), patch(
        "app.services.memory_embedding.generate_embedding",
    ) as mock_embed:
        memories = extract_memories_for_claims(db_session, [claim])

    assert memories == []
    mock_embed.assert_not_called()


def test_embedding_failure_propagates(db_session):
    """If embedding raises, the exception propagates and the caller rolls back."""
    from app.services.errors import OllamaUnavailableError

    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="C.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0, "M.")],
    ), patch(
        "app.services.memory_embedding.generate_embedding",
        side_effect=OllamaUnavailableError("down"),
    ):
        with pytest.raises(OllamaUnavailableError):
            extract_memories_for_claims(db_session, [claim])

    # Rollback the transaction (as a caller would).
    db_session.rollback()

    from sqlalchemy import select
    assert list(db_session.scalars(select(Memory)).all()) == []


def test_rollback_removes_memories_and_embeddings(db_session):
    """After successful extraction + embedding, a caller rollback undoes both."""
    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="C.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0, "M.")],
    ), patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=[0.1] * 768,
    ):
        memories = extract_memories_for_claims(db_session, [claim])

    # Memory created and embedded in-session.
    assert len(memories) == 1
    assert memories[0].embedding is not None
    memory_id = memories[0].id

    db_session.rollback()

    # Rollback wipes both the memory and its embedding.
    from sqlalchemy import select
    assert db_session.get(Memory, memory_id) is None
    assert list(db_session.scalars(select(Memory)).all()) == []


def test_no_commit_inside_service(db_session, test_engine):
    """Verify no commit happened: a fresh session sees no rows after rollback."""
    from sqlalchemy.orm import Session

    doc = _make_document(db_session)
    claim = ExtractedClaim(claim_text="C.", document_id=doc.id, chunk_index=0, confidence=0.9)

    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[_cand(0, "M.")],
    ), patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=[0.1] * 768,
    ):
        memories = extract_memories_for_claims(db_session, [claim])

    memory_id = memories[0].id

    db_session.rollback()

    # Fresh session — sees only committed data (nothing).
    with Session(bind=test_engine) as fresh:
        assert fresh.get(Memory, memory_id) is None


def test_source_document_and_chunk_preserved(db_session):
    """The source_document_id and source_chunk_index from the original
    ExtractedClaim are preserved on the created Memory, regardless of
    what the LLM produces.
    """
    # Create multiple documents so we can verify distinct source attribution.
    doc_a = _make_document(db_session, title="Doc A")
    doc_b = _make_document(db_session, title="Doc B")

    claims = [
        ExtractedClaim(
            claim_text="Claim from doc A, chunk 0.",
            document_id=doc_a.id,
            chunk_index=0,
            confidence=0.9,
        ),
        ExtractedClaim(
            claim_text="Claim from doc B, chunk 5.",
            document_id=doc_b.id,
            chunk_index=5,
            confidence=0.8,
        ),
    ]

    # Candidates select claims 1 and 0 (out of order) to prove the
    # claim_index → claim mapping is preserved correctly.
    with patch(
        "app.services.memory_extraction.extract_memory_candidates",
        return_value=[
            _cand(1, "Memory from doc B."),   # claim_index=1 -> doc B
            _cand(0, "Memory from doc A."),   # claim_index=0 -> doc A
        ],
    ), patch(
        "app.services.memory_embedding.generate_embedding",
        return_value=[0.1] * 768,
    ):
        memories = extract_memories_for_claims(db_session, claims)

    assert len(memories) == 2

    # Memory 0 came from claim_index=1 -> doc_b, chunk 5.
    assert memories[0].source_document_id == doc_b.id
    assert memories[0].source_chunk_index == 5
    assert memories[0].content == "Memory from doc B."

    # Memory 1 came from claim_index=0 -> doc_a, chunk 0.
    assert memories[1].source_document_id == doc_a.id
    assert memories[1].source_chunk_index == 0
    assert memories[1].content == "Memory from doc A."

    # Sanity: the source IDs are not fabricated by the LLM — they're
    # the actual document IDs created above.
    assert memories[0].source_document_id != memories[1].source_document_id