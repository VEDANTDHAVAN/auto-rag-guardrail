import os


def validate_vector_config():
    backend = os.getenv("VECTOR_DB", "chroma").strip().lower()
    if backend not in {"qdrant", "chroma"}:
        raise ValueError(f"Unsupported VECTOR_DB: {backend}")

    if backend == "chroma":
        path = os.getenv("CHROMA_PATH", "./data/chroma").strip()
        if not path:
            raise ValueError("CHROMA_PATH cannot be empty")
    else:
        url = os.getenv("QDRANT_URL", "").strip()
        if not url:
            path = os.getenv("QDRANT_PATH", "./data/qdrant").strip()
            if not path:
                raise ValueError("QDRANT_PATH cannot be empty")


def get_vector_store(collection_name=None):
    validate_vector_config()
    backend = os.getenv("VECTOR_DB", "chroma").strip().lower()
    if backend == "qdrant":
        from app.vectorstores.qdrant_store import QdrantVectorStore
        return QdrantVectorStore(collection_name=collection_name)
    if backend == "chroma":
        from app.vectorstores.chroma_store import ChromaVectorStore
        return ChromaVectorStore(collection_name=collection_name)
    raise ValueError(f"Unsupported VECTOR_DB: {backend}")
