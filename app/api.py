from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import tempfile
import os

from app.chunking import parse_pdf_chunks

app = FastAPI(title="Auto-RAG Guardrail API", version="1.0")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 10


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest/pdf")
async def ingest_pdf(file: UploadFile = File(...), domain: str = "general"):
    suffix = os.path.splitext(file.filename or "document.pdf")[1] or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        chunks = parse_pdf_chunks(path)
        return {"document": file.filename, "domain": domain, "chunk_count": len(chunks),
                "chunks": [chunk.to_payload() | {"domain": domain} for chunk in chunks]}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        os.remove(path)


@app.post("/query")
def query(request: QueryRequest):
    return {"answer": "Insufficient evidence: connect a retriever and evidence store before querying.",
            "citations": [], "top_k": request.top_k}
