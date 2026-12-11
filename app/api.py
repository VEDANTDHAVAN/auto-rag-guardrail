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
def health_check():
    from app.health import health
    try:
        from app.vectorstores.factory import get_vector_store
        store = get_vector_store()
        store_health = store.health()
        health.set_component("vector_db", store_health["status"], str(store_health))
        snapshot = health.snapshot()
        snapshot["vector_store"] = store_health
        return snapshot
    except Exception as exc:
        health.set_component("vector_db", "failed", exc.__class__.__name__)
        snapshot = health.snapshot()
        snapshot["vector_store"] = {"active_backend": os.getenv("VECTOR_DB", "chroma"), "status": "failed", "error": str(exc)}
        return snapshot


@app.get("/health/live")
def live():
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
