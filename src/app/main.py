from fastapi import Depends, FastAPI, Query, status, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import select
from app.db.database import get_db
from app.models.document import Document
from app.schemas import AskRequest, AskResponse, AskSource, DocumentCreate, DocumentResponse, SearchRequest, SearchResponse, SearchResult
from app.services.document_ingestion import ingest_document_chunks
from app.services.generation import generate_answer
from app.services.retrieval import search_similar_chunks

app = FastAPI()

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

    if not pairs:
        return AskResponse(
            question=payload.question,
            answer=(
                "I don't have enough indexed information to answer that question. "
                "Please add relevant documents first."
            ),
            sources=[],
        )

    context = "\n\n".join(
        f"[document_id={chunk.document_id}, chunk_index={chunk.chunk_index}]\n"
        f"{chunk.content}"
        for chunk, _ in pairs
    )

    answer = generate_answer(payload.question, context)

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
            for chunk, _ in pairs
        ],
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

    try:
        ingest_document_chunks(db, doc)
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create document",
        )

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