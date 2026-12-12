import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.vectorstores.base import BaseVectorStore


def _writable_directory(path: str) -> None:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / ".write-test"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except Exception as exc:
        raise ValueError(f"Vector storage path is not writable: {path}") from exc


class ChromaVectorStore(BaseVectorStore):
    def __init__(self, collection_name: Optional[str] = None, path: Optional[str] = None):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("chromadb is required for VECTOR_DB=chroma") from exc

        self.path = path if path is not None else os.getenv("CHROMA_PATH", "./data/chroma")
        _writable_directory(self.path)
        self.location = os.path.abspath(self.path)
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION", "documents")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.backend = "chroma"
        self.client = chromadb.PersistentClient(path=self.path)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, ids: List[str], embeddings: List[List[float]], documents: List[str],
               metadatas: Optional[List[Dict[str, Any]]] = None) -> None:
        metadatas = metadatas or [{} for _ in ids]
        if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise ValueError("ids, embeddings, documents, and metadatas must have equal lengths")
        clean_metadatas = []
        for metadata in metadatas:
            clean = dict(metadata)
            clean.setdefault("source", clean.get("source_file", "unknown"))
            clean.setdefault("embedding_model", self.embedding_model)
            clean = {key: value for key, value in clean.items() if value is not None and isinstance(value, (str, int, float, bool))}
            clean_metadatas.append(clean)
        self.collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=clean_metadatas)

    def _translate_where(self, where: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not where:
            return None
        if len(where) == 1:
            key, value = next(iter(where.items()))
            if isinstance(value, dict):
                if "$ne" in value:
                    return {key: {"$ne": value["$ne"]}}
                if "$in" in value:
                    return {key: {"$in": value["$in"]}}
                if "$nin" in value:
                    return {key: {"$nin": value["$nin"]}}
                for operator in ("$gt", "$gte", "$lt", "$lte"):
                    if operator in value:
                        return {key: {operator: value[operator]}}
            return {key: {"$eq": value}}
        clauses = []
        for key, val in where.items():
            if isinstance(val, dict):
                clauses.append({key: val})
            else:
                clauses.append({key: {"$eq": val}})
        return {"$and": clauses}

    def search(self, query_embedding: List[float], top_k: int = 10,
               where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        response = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=self._translate_where(where),
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        ids = response.get("ids", [[]])[0]
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]
        results = []
        for point_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            metadata = metadata or {}
            results.append({
                "id": str(point_id),
                "text": document or "",
                "metadata": metadata,
                "score": max(0.0, 1.0 - float(distance)),
                "source": metadata.get("source") or metadata.get("source_file") or "unknown",
            })
        return results

    def delete(self, ids: List[str]) -> None:
        if ids:
            self.collection.delete(ids=ids)

    def count(self) -> int:
        return int(self.collection.count())

    def get_all(self) -> Dict[str, Any]:
        response = self.collection.get(include=["documents", "metadatas", "embeddings"])
        return {
            "ids": list(response.get("ids", [])),
            "embeddings": list(response.get("embeddings", [])),
            "documents": list(response.get("documents", [])),
            "metadatas": list(response.get("metadatas", [])),
        }

    def health(self) -> Dict[str, Any]:
        try:
            count = self.count()
            status = "ready"
        except Exception as exc:
            count = 0
            status = f"failed: {exc.__class__.__name__}"
        return {
            "active_backend": "chroma",
            "storage": self.location,
            "collection": self.collection_name,
            "document_count": count,
            "status": status,
        }

    def reset_collection(self) -> None:
        """Delete and recreate this collection, used during embedding-dimension migrations."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
