import os
import shutil
import traceback
from typing import List
from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks
from api.schemas_api import QueryRequest, QueryResponse, IngestResponse
from api.services.research_service import ask_question
from api.services.ingest_service import ingest_paper

PAPERS_DIR = "data/papers"
router = APIRouter()


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        return ask_question(query=request.query, top_k=request.top_k)
    except Exception:
        traceback.print_exc()
        raise


@router.post("/ingest", response_model=IngestResponse)
def ingest(file: UploadFile = File(...)):
    """
    Upload a PDF and ingest it into the RAG pipeline.
    Stores text chunks, tables, and CLIP figure embeddings in Pinecone.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    os.makedirs(PAPERS_DIR, exist_ok=True)
    pdf_path = os.path.join(PAPERS_DIR, file.filename)

    try:
        with open(pdf_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        stats = ingest_paper(pdf_path)

        return IngestResponse(
            paper       = stats["paper"],
            text_chunks = stats["text_chunks"],
            images      = stats["images"],
            tables      = stats["tables"],
            message     = f"Successfully ingested '{stats['paper']}'"
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/batch")
def ingest_batch(files: List[UploadFile] = File(...)):
    """
    Upload multiple PDFs and ingest them all.
    """
    results = []
    errors  = []

    for file in files:
        if not file.filename.endswith(".pdf"):
            errors.append({"file": file.filename, "error": "Not a PDF"})
            continue

        os.makedirs(PAPERS_DIR, exist_ok=True)
        pdf_path = os.path.join(PAPERS_DIR, file.filename)

        try:
            with open(pdf_path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            stats = ingest_paper(pdf_path)
            results.append({
                "paper":       stats["paper"],
                "text_chunks": stats["text_chunks"],
                "images":      stats["images"],
                "tables":      stats["tables"],
                "status":      "success"
            })
        except Exception as e:
            traceback.print_exc()
            errors.append({"file": file.filename, "error": str(e)})

    return {
        "ingested": len(results),
        "failed":   len(errors),
        "results":  results,
        "errors":   errors
    }


@router.get("/papers")
def list_papers():
    """List all ingested papers."""
    try:
        from app.vectorstore.pinecone_store import PineconeStore
        papers = PineconeStore().list_ingested_papers()
        return {"papers": papers, "count": len(papers)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
def health():
    return {"status": "ok"}