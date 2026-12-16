from fastapi import Depends, FastAPI, Query, Request, status, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import select
from app.db.database import get_db
from app.models.document import Document
from app.models.memory import MemoryType
from app.schemas import AskRequest, AskResponse, AskSource, CitationValidationOut, ContradictionClaimOut, ContradictionDetectRequest, ContradictionDetectResponse, ContradictionOut, DocumentClaimIngestionResponse, DocumentCreate, DocumentProcessingClaimsOut, DocumentProcessingContradictionsOut, DocumentProcessingMemoriesOut, DocumentProcessingResponse, DocumentResponse, InvalidCitationOut, InvalidMemoryCitationOut, MemoryCitationValidationOut, MemoryDetailOut, MemoryHistoryOut, MemoryListOut, MemoryOut, MemorySource, SearchRequest, SearchResponse, SearchResult
from app.services.citations import validate_citations, validate_memory_citations
from app.services.claim_ingestion import EXTRACTION_PROMPT_VERSION
from app.services.context_builder import build_context
from app.services.contradiction_service import find_contradictions
from app.services.document_claim_ingestion import ingest_document_claims
from app.services.document_ingestion import ingest_document_chunks
from app.services.document_processing import process_document
from app.services.embedding import generate_embedding
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError
from app.services.generation import generate_answer
from app.services.memory_inspection import get_memory_by_id, get_memory_history
from app.services.memory_persistence import get_active_memories
from app.services.memory_retrieval import search_memories_by_vector
from app.services.retrieval import search_chunks_by_vector, search_similar_chunks
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

app = FastAPI()

@app.exception_handler(OllamaUnavailableError)
async def ollama_unavailable_handler(request: Request, exc: OllamaUnavailableError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


@app.exception_handler(OllamaBadResponseError)
async def ollama_bad_response_handler(request: Request, exc: OllamaBadResponseError):
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": str(exc)},
    )

@app.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
)
def ask(body: AskRequest, db: Session = Depends(get_db)):
    """Answer a question using retrieved documents and memories.

    Pipeline:
      1. Generate the question embedding ONCE.
      2. Retrieve document chunks (search_chunks_by_vector).
      3. Retrieve active memories (search_memories_by_vector).
      4. Build unified context (build_context).
      5. If both sources are empty, return an insufficient-info
         response without calling the LLM.
      6. Generate the answer (generate_answer).
      7. Validate document citations (validate_citations).
      8. Validate memory citations (validate_memory_citations).
      9. Return the response with both source collections and both
         validation reports.

    MemorySource objects are populated from the retrieved Memory
    records, not from the LLM's output — the memory_id and its
    provenance are application-owned.
    """
    # 1. Generate the question embedding once.
    query_vec = generate_embedding(body.question, model=settings.EMBEDDING_MODEL)

    # 2. Retrieve document chunks.
    chunk_pairs = search_chunks_by_vector(db, query_vec, limit=body.limit)
    chunks = [chunk for chunk, _ in chunk_pairs]

    # 3. Retrieve active memories.
    memory_pairs = search_memories_by_vector(
        db,
        query_vec,
        limit=body.limit,
    )
    memories = [memory for memory, _ in memory_pairs]

    # 4. Build unified context.
    context = build_context(chunks, memories)

    # 5. Insufficient-information response when neither source returned.
    if not context:
        return AskResponse(
            question=body.question,
            answer=(
                "I don't have enough indexed information to answer that question. "
                "Please add relevant documents or process existing documents "
                "for memories first."
            ),
            sources=[],
            memories=[],
            citation_validation=CitationValidationOut(
                has_citations=False,
                all_valid=True,
                invalid_citations=[],
            ),
            memory_citation_validation=MemoryCitationValidationOut(
                has_citations=False,
                all_valid=True,
                invalid_citations=[],
            ),
        )

    # 6. Generate the answer.
    answer = generate_answer(body.question, context)

    # 7. Validate document citations.
    document_report = validate_citations(answer, chunks)

    # 8. Validate memory citations.
    memory_report = validate_memory_citations(answer, memories)

    # 9. Build the response.
    return AskResponse(
        question=body.question,
        answer=answer,
        sources=[
            AskSource(
                document_id=chunk.document_id,
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
            )
            for chunk in chunks
        ],
        memories=[
            MemorySource(
                memory_id=memory.id,
                content=memory.content,
                memory_type=memory.memory_type,
                confidence=memory.confidence,
                source_document_id=memory.source_document_id,
                source_chunk_index=memory.source_chunk_index,
            )
            for memory in memories
        ],
        citation_validation=CitationValidationOut(
            has_citations=bool(document_report.valid or document_report.invalid),
            all_valid=document_report.all_valid,
            invalid_citations=[
                InvalidCitationOut(
                    document_id=c.document_id,
                    chunk_index=c.chunk_index,
                )
                for c in document_report.invalid
            ],
        ),
        memory_citation_validation=MemoryCitationValidationOut(
            has_citations=bool(memory_report.valid or memory_report.invalid),
            all_valid=memory_report.all_valid,
            invalid_citations=[
                InvalidMemoryCitationOut(memory_id=c.memory_id)
                for c in memory_report.invalid
            ],
        ),
    )

@app.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
)
def search_documents(
    body: SearchRequest,
    db: Session = Depends(get_db),
):
    pairs = search_similar_chunks(db, body.query, limit=body.limit)

    return SearchResponse(
        query=body.query,
        results=[
            SearchResult(
                document_id=chunk.document_id,
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                distance=distance,
            )
            for chunk, distance in pairs
        ],
    )

@app.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_document(
    payload: DocumentCreate,
    db: Session = Depends(get_db),
):
    doc = Document(
        title=payload.title,
        content=payload.content,
        source=payload.source,
    )
    db.add(doc)
    db.flush()  # get doc.id without committing

    ingest_document_chunks(db, doc)
    db.commit()

    db.refresh(doc)
    return doc

@app.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK
)
def get_document_by_id(document_id : int,db : Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with id {document_id} not found"
        )
    return doc

@app.get(
    "/documents",
    response_model=list[DocumentResponse],
    status_code=status.HTTP_200_OK
)
def get_documents(
    skip: int = Query(default=0, ge=0, description="Number of documents to skip"),
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of documents to return (1–100)",
    ),
    db: Session = Depends(get_db),
):
    stmt = (
        select(Document)
        .order_by(Document.created_at.desc(), Document.id.desc())
        .offset(skip)
        .limit(limit)
    )
    return db.execute(stmt).scalars().all()

@app.post(
    "/documents/{document_id}/claims/extract",
    response_model=DocumentClaimIngestionResponse,
    status_code=status.HTTP_200_OK,
)
def extract_document_claims(
    document_id: int,
    db: Session = Depends(get_db),
):
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with id {document_id} not found",
        )

    try:
        chunks_processed, claims_extracted = ingest_document_claims(
            db,
            doc,
            model=settings.GENERATION_MODEL,
            prompt_version=EXTRACTION_PROMPT_VERSION,
        )
        db.commit()
    except Exception:
        db.rollback()
        raise

    return DocumentClaimIngestionResponse(
        document_id=doc.id,
        chunks_processed=chunks_processed,
        claims_extracted=claims_extracted,
    )

@app.post(
    "/documents/contradictions/detect",
    response_model=ContradictionDetectResponse,
    status_code=status.HTTP_200_OK,
)
def detect_document_contradictions(
    body: ContradictionDetectRequest,
    db: Session = Depends(get_db),
):
    # If a specific document is requested, verify it exists.
    if body.document_id is not None:
        if db.get(Document, body.document_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document with id {body.document_id} not found",
            )

    try:
        contradictions = find_contradictions(
            db,
            document_id=body.document_id,
            include_same_document=body.include_same_document,
            max_pairs=body.max_pairs,
            min_confidence=body.min_confidence,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    return ContradictionDetectResponse(
        detected=bool(contradictions),
        contradictions=[
            ContradictionOut(
                claim_a=ContradictionClaimOut(
                    claim_text=c.claim_a.claim_text,
                    document_id=c.claim_a.document_id,
                    chunk_index=c.claim_a.chunk_index,
                    confidence=c.claim_a.confidence,
                ),
                claim_b=ContradictionClaimOut(
                    claim_text=c.claim_b.claim_text,
                    document_id=c.claim_b.document_id,
                    chunk_index=c.claim_b.chunk_index,
                    confidence=c.claim_b.confidence,
                ),
                explanation=c.explanation,
                confidence=c.confidence,
            )
            for c in contradictions
        ],
    )



@app.post(
    "/documents/{document_id}/memories/extract",
    response_model=DocumentProcessingResponse,
    status_code=status.HTTP_200_OK,
)
def extract_document_memories(
    document_id: int,
    db: Session = Depends(get_db),
):
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with id {document_id} not found",
        )

    try:
        result = process_document(db, doc)
        db.commit()
    except Exception:
        db.rollback()
        raise

    return DocumentProcessingResponse(
        document_id=doc.id,
        status="completed",
        claims=DocumentProcessingClaimsOut(
            chunks_processed=result.claims.chunks_processed,
            claims_extracted=result.claims.claims_extracted,
        ),
        memories=DocumentProcessingMemoriesOut(
            candidates_extracted=result.memories.candidates_extracted,
            created=result.memories.created,
            duplicates=result.memories.duplicates,
            superseded=result.memories.superseded,
        ),
        contradictions=DocumentProcessingContradictionsOut(
            detected=result.contradictions.detected,
            count=result.contradictions.count,
        ),
    )

@app.get("/memories", response_model=MemoryListOut, status_code=200)
def list_memories(
    user_id: int | None = None,
    memory_type: MemoryType | None = None,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """List active memories.

    Note: user_id is unauthenticated. Safe only in single-user mode.
    Multi-user deployments MUST derive user_id from auth, not from
    this query parameter.
    """
    memories = get_active_memories(
        db, user_id=user_id, memory_type=memory_type, offset=skip, limit=limit
    )
    return MemoryListOut(
        memories=[MemoryOut.model_validate(m) for m in memories],
        skip=skip,
        limit=limit,
        returned=len(memories),
    )


@app.get(
    "/memories/{memory_id}",
    response_model=MemoryDetailOut,
    status_code=200,
)
def get_memory(memory_id: int, db: Session = Depends(get_db)):
    """Inspect a single memory with its full provenance.

    Includes inactive (superseded) memories — unlike GET /memories,
    which returns active only.

    Response includes:
      - Full memory fields (content, type, confidence, lifecycle).
      - Nested source_document (id + title, or null if deleted).
      - superseded_by_memory (slim reference, or null if active).
      - supersedes (list of slim references, empty if never superseded
        any memory).
    """
    memory = get_memory_by_id(db, memory_id)
    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory with id {memory_id} not found",
        )
    return MemoryDetailOut.model_validate(memory)


@app.get(
    "/memories/{memory_id}/history",
    response_model=MemoryHistoryOut,
    status_code=200,
)
def get_memory_history_endpoint(memory_id: int, db: Session = Depends(get_db)):
    """Inspect the supersession chain of a memory.

    Returns the full chain ordered by created_at ascending, plus the
    current (tip) memory and a truncated flag indicating whether the
    walk hit max_depth.

    For linear chains (A → B → C), returns the complete sequence.
    For consolidation (one memory superseding multiple), returns all
    predecessors + the given memory, ordered chronologically.
    """
    memory = get_memory_by_id(db, memory_id)
    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory with id {memory_id} not found",
        )

    chain, truncated = get_memory_history(db, memory)

    # Current = tip of the chain (no successor).
    candidates = [m for m in chain if m.superseded_by is None]
    if len(candidates) == 1:
        current = candidates[0]
    elif len(candidates) > 1:
        current = max(candidates, key=lambda m: (m.created_at, m.id))
        logger.warning(
            "Memory history for memory %d has %d tips (expected 1)",
            memory_id,
            len(candidates),
        )
    else:
        current = max(chain, key=lambda m: (m.created_at, m.id))
        logger.warning(
            "Memory history for memory %d has no tip (all superseded)",
            memory_id,
        )

    return MemoryHistoryOut(
        memory_id=memory.id,
        chain=[MemoryOut.model_validate(m) for m in chain],
        current=MemoryOut.model_validate(current),
        truncated=truncated,
    )
