from fastapi import Depends, FastAPI, Query, Request, status, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import select
from app.db.database import get_db
from app.models.document import Document
from app.schemas import AskRequest, AskResponse, AskSource, CitationValidationOut, ContradictionClaimOut, ContradictionDetectRequest, ContradictionDetectResponse, ContradictionOut, DocumentClaimIngestionResponse, DocumentCreate, DocumentProcessingClaimsOut, DocumentProcessingContradictionsOut, DocumentProcessingMemoriesOut, DocumentProcessingResponse, DocumentResponse, InvalidCitationOut, SearchRequest, SearchResponse, SearchResult
from app.services.citations import validate_citations
from app.services.claim_ingestion import EXTRACTION_PROMPT_VERSION
from app.services.contradiction_service import find_contradictions
from app.services.document_claim_ingestion import ingest_document_claims
from app.services.document_ingestion import ingest_document_chunks
from app.services.document_processing import process_document
from app.services.errors import OllamaBadResponseError, OllamaUnavailableError
from app.services.generation import generate_answer
from app.services.retrieval import search_similar_chunks
from app.core.config import settings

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
def ask(
    payload: AskRequest,
    db: Session = Depends(get_db),
):
    pairs = search_similar_chunks(db, payload.question, limit=payload.limit)

    # Empty retrieval: no context, no model call.
    if not pairs:
        return AskResponse(
            question=payload.question,
            answer=(
                "I don't have enough indexed information to answer that question. "
                "Please add relevant documents first."
            ),
            sources=[],
            citation_validation=CitationValidationOut(
                has_citations=False,
                all_valid=True,
                invalid_citations=[],
            ),
        )

    chunks = [chunk for chunk, _ in pairs]

    context = "\n\n".join(
        f"[document_id={chunk.document_id}, chunk_index={chunk.chunk_index}]\n"
        f"{chunk.content}"
        for chunk in chunks
    )

    answer = generate_answer(payload.question, context)

    report = validate_citations(answer, chunks)

    return AskResponse(
        question=payload.question,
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
        citation_validation=CitationValidationOut(
            has_citations=bool(report.valid or report.invalid),
            all_valid=report.all_valid,
            invalid_citations=[
                InvalidCitationOut(
                    document_id=c.document_id,
                    chunk_index=c.chunk_index,
                )
                for c in report.invalid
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