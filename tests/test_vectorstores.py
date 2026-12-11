import os
import pytest

pytest.importorskip("chromadb")
pytest.importorskip("qdrant_client")

from app.vectorstores.chroma_store import ChromaVectorStore
from app.vectorstores.qdrant_store import QdrantVectorStore
from app.vectorstores.factory import get_vector_store, validate_vector_config


@pytest.fixture(params=["chroma", "qdrant"])
def store(request, tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_DB", request.param)
    monkeypatch.setenv("EMBEDDING_MODEL", "test-model")
    if request.param == "chroma":
        monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
        monkeypatch.setenv("CHROMA_COLLECTION", "test_documents")
        return ChromaVectorStore()
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("QDRANT_COLLECTION", "test_documents")
    return QdrantVectorStore()


def test_upsert_search_filter_duplicate_delete_and_health(store):
    ids = ["chunk-a", "chunk-b"]
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    documents = ["alpha report", "beta report"]
    metadatas = [
        {"source_file": "a.pdf", "page": 1, "domain": "alpha"},
        {"source_file": "b.pdf", "page": 2, "domain": "beta"},
    ]

    store.upsert(ids, embeddings, documents, metadatas)
    assert store.count() == 2

    results = store.search([1.0, 0.0, 0.0], top_k=2)
    assert results
    assert results[0]["text"] == "alpha report"
    assert set(results[0]) >= {"id", "text", "metadata", "score", "source"}

    filtered = store.search([1.0, 0.0, 0.0], top_k=2, where={"domain": "beta"})
    assert len(filtered) == 1
    assert filtered[0]["metadata"]["source_file"] == "b.pdf"

    store.upsert(["chunk-a"], [[1.0, 0.0, 0.0]], ["alpha updated"], [{"source_file":"a.pdf","page":1,"domain":"alpha"}])
    assert store.count() == 2

    store.delete(["chunk-a"])
    assert store.count() == 1

    health = store.health()
    assert health["active_backend"] == store.backend
    assert health["collection"]
    assert health["document_count"] == 1
    assert health["status"] == "ready"


def test_factory_selects_configured_backend(monkeypatch, tmp_path):
    monkeypatch.setenv("VECTOR_DB", "chroma")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION", "factory_collection")
    assert get_vector_store().backend == "chroma"

    monkeypatch.setenv("VECTOR_DB", "qdrant")
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("QDRANT_COLLECTION", "factory_collection")
    assert get_vector_store().backend == "qdrant"


def test_invalid_backend_and_empty_paths(monkeypatch):
    monkeypatch.setenv("VECTOR_DB", "milvus")
    with pytest.raises(ValueError, match="Unsupported VECTOR_DB"):
        validate_vector_config()

    monkeypatch.setenv("VECTOR_DB", "chroma")
    monkeypatch.setenv("CHROMA_PATH", "")
    with pytest.raises(ValueError, match="CHROMA_PATH"):
        validate_vector_config()
