import uuid

from fastapi import FastAPI, UploadFile, HTTPException

from backend.config import settings
from backend.models import (
    DeleteResponse,
    DocumentInfo,
    QueryRequest,
    QueryResponse,
    SourceChunk,
    UploadResponse,
)
from backend.rag.chunker import chunk_text
from backend.rag.generator import generate_answer
from backend.rag.parser import parse_document
from backend.rag.retriever import (
    add_chunks,
    delete_document,
    list_documents,
    query_chunks,
)

app = FastAPI(title="Naive RAG API")

ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile):
    """Upload a document, parse, chunk, embed, and store it."""
    suffix = (
        file.filename.rsplit(".", 1)[-1].lower()
        if file.filename and "." in file.filename
        else ""
    )
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, detail=f"Unsupported file type: .{suffix}"
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    text = parse_document(file_bytes, file.filename)
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted from the document",
        )

    chunks = chunk_text(text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

    doc_id = uuid.uuid4().hex
    num_chunks = add_chunks(doc_id, file.filename, chunks)

    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        num_chunks=num_chunks,
        message=f"Successfully uploaded and processed '{file.filename}' into {num_chunks} chunks.",
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Accept a question, retrieve relevant chunks, generate an answer."""
    sources = query_chunks(req.question, top_k=req.top_k)

    if not sources:
        return QueryResponse(
            answer="No documents have been uploaded yet. Please upload some documents first.",
            sources=[],
        )

    answer = generate_answer(req.question, sources)

    return QueryResponse(
        answer=answer,
        sources=[
            SourceChunk(
                text=s["text"],
                document_name=s["document_name"],
                chunk_index=s["chunk_index"],
            )
            for s in sources
        ],
    )


@app.get("/documents", response_model=list[DocumentInfo])
async def get_documents():
    """List all uploaded documents."""
    docs = list_documents()
    return [DocumentInfo(**d) for d in docs]


@app.delete("/documents/{doc_id}", response_model=DeleteResponse)
async def remove_document(doc_id: str):
    """Delete a document and all its chunks."""
    delete_document(doc_id)
    return DeleteResponse(doc_id=doc_id, message=f"Document {doc_id} deleted.")
