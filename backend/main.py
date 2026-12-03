"""
main.py
--------
FastAPI entrypoint. Wires together every module built so far into a
working HTTP API:

  POST /upload          -> ingest a PDF (extract, OCR fallback, chunk, embed, store)
  POST /query            -> ask a natural-language question, get grounded answer + citations
  GET  /documents        -> list all ingested documents
  DELETE /documents/{name} -> remove a document from the index
  GET  /health            -> simple liveness check

Run with: uvicorn backend.main:app --reload
Interactive docs at: http://localhost:8000/docs
"""

import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.config import RAW_PDF_DIR, MAX_UPLOAD_SIZE_MB, ALLOWED_EXTENSIONS, TOP_K_RESULTS
from backend.ingestion.pdf_extractor import extract_native_text
from backend.ingestion.ocr_processor import process_ocr_fallback
from backend.ingestion.chunker import chunk_pages
from backend.vectorstore.chroma_store import (
    add_chunks, list_ingested_documents, get_document_count, delete_document,
)
from backend.rag.retriever import retrieve_relevant_chunks, retrieve_related_provisions
from backend.rag.llm_client import generate_answer
from backend.models.schemas import (
    UploadResponse, QueryRequest, QueryResponse, CitationResponse,
    DocumentListResponse, DeleteResponse, RelatedProvisionResponse,
)

app = FastAPI(
    title="AI-Powered Government Knowledge Repository",
    description="Ask natural-language questions over government orders, circulars, "
                "notifications, and policies -- with verifiable citations.",
    version="1.0.0",
)

# Permissive CORS for hackathon demo (Streamlit runs on a different port).
# NOTE: tighten this before any real deployment -- see security notes at the end.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and fully ingest a PDF:
    extract native text -> OCR fallback for scanned pages -> chunk -> embed -> store.
    """
    # --- validation ---
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Only {ALLOWED_EXTENSIONS} files are supported.")

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise HTTPException(400, f"File exceeds {MAX_UPLOAD_SIZE_MB}MB limit.")

    # --- save to disk ---
    save_path = RAW_PDF_DIR / file.filename
    with open(save_path, "wb") as f:
        f.write(contents)

    try:
        # --- extraction pipeline ---
        pages = extract_native_text(str(save_path))
        ocr_pages_used = sum(1 for p in pages if p.needs_ocr)
        pages = process_ocr_fallback(str(save_path), pages)

        chunks = chunk_pages(pages)
        if not chunks:
            raise HTTPException(
                422,
                "No extractable text found in this document, even after OCR. "
                "It may be blank, corrupted, or an unsupported scan quality."
            )

        chunks_created = add_chunks(chunks)

        return UploadResponse(
            filename=file.filename,
            pages_processed=len(pages),
            chunks_created=chunks_created,
            ocr_pages_used=ocr_pages_used,
            message="Document ingested successfully.",
        )

    except HTTPException:
        raise
    except Exception as e:
        # Clean up the saved file if ingestion failed, so it doesn't
        # sit around looking "uploaded" when it isn't actually indexed.
        if save_path.exists():
            save_path.unlink()
        raise HTTPException(500, f"Ingestion failed: {str(e)}")


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    """
    Ask a natural-language question. Retrieves relevant chunks and
    generates a grounded, citation-backed answer. Also surfaces a
    small set of "related provisions" -- other sections the semantic
    search found relevant but that weren't used in the direct answer --
    as lightweight support for finding related regulations, without a
    separate precedent-matching system.
    """
    top_k = request.top_k or TOP_K_RESULTS
    chunks = retrieve_relevant_chunks(request.question, top_k=top_k)
    result = generate_answer(request.question, chunks)

    related = retrieve_related_provisions(request.question, exclude_chunks=chunks)

    return QueryResponse(
        answer=result["answer"],
        citations=[CitationResponse(**c) for c in result["citations"]],
        grounded=result["grounded"],
        related_provisions=[
            RelatedProvisionResponse(
                document=r["source_file"],
                page=r["page_number"],
                excerpt=(r["text"][:200].strip() + ("..." if len(r["text"]) > 200 else "")),
            )
            for r in related
        ],
    )


@app.get("/documents", response_model=DocumentListResponse)
def get_documents():
    """List all documents currently indexed in the knowledge base."""
    docs = list_ingested_documents()
    total = get_document_count()
    return DocumentListResponse(documents=docs, total_chunks=total)


@app.delete("/documents/{filename}", response_model=DeleteResponse)
def remove_document(filename: str):
    """Remove a document's chunks from the vector store and delete its file."""
    delete_document(filename)

    file_path = RAW_PDF_DIR / filename
    if file_path.exists():
        file_path.unlink()

    return DeleteResponse(filename=filename, message="Document removed.")
