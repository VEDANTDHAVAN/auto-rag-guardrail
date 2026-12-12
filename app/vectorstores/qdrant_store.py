import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.vectorstores.base import BaseVectorStore


def _qdrant_id(point_id: str) -> str:
    try:
        return str(uuid.UUID(str(point_id)))
    except Exception:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, str(point_id)))


def _writable_directory(path: str) -> None:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / ".write-test"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except Exception as exc:
        raise ValueError(f"Vector storage path is not writable: {path}") from exc


class QdrantVectorStore(BaseVectorStore):
    def __init__(self, collection_name: Optional[str] = None, path: Optional[str] = None,
                 url: Optional[str] = None, api_key: Optional[str] = None):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:
            raise RuntimeError("qdrant-client is required for VECTOR_DB=qdrant") from exc

        self.url = (url if url is not None else os.getenv("QDRANT_URL", "")).strip()
        self.api_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY", "")
        self.path = path if path is not None else os.getenv("QDRANT_PATH", "./data/qdrant")
        self.collection_name = collection_name or os.getenv("QDRANT_COLLECTION", "documents")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.backend = "qdrant"

        if self.url:
            self.location = self.url
            self.client = QdrantClient(url=self.url, api_key=self.api_key or None, timeout=30)
        else:
            _writable_directory(self.path)
            self.location = os.path.abspath(self.path)
            self.client = QdrantClient(path=self.path)

        names = [item.name for item in self.client.get_collections().collections]
        self._vector_size = None
        self._target_embedding_size = None
        self._collection_exists = self.collection_name in names

    def upsert(self, ids: List[str], embeddings: List[List[float]], documents: List[str],
               metadatas: Optional[List[Dict[str, Any]]] = None) -> None:
        from qdrant_client.models import PointStruct
        metadatas = metadatas or [{} for _ in ids]
        if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise ValueError("ids, embeddings, documents, and metadatas must have equal lengths")
        if embeddings:
            vector_size = len(embeddings[0])
            if not self._collection_exists:
                from qdrant_client.models import Distance, VectorParams
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
                self._collection_exists = True
        points = []
        for point_id, embedding, document, metadata in zip(ids, embeddings, documents, metadatas):
            payload = dict(metadata)
            payload["text"] = document
            payload["document"] = document
            payload.setdefault("source", payload.get("source_file", "unknown"))
            payload.setdefault("embedding_model", self.embedding_model)
            payload["original_id"] = point_id
            points.append(PointStruct(id=_qdrant_id(point_id), vector=embedding, payload=payload))
        self.client.upsert(collection_name=self.collection_name, points=points)

    def _translate_where(self, where: Optional[Dict[str, Any]]):
        if not where:
            return None
        from qdrant_client.models import FieldCondition, Filter, MatchValue, MatchAny, Range
        conditions = []
        for key, value in where.items():
            if isinstance(value, dict):
                if "$eq" in value:
                    conditions.append(FieldCondition(key=key, match=MatchValue(value=value["$eq"])))
                elif "$in" in value:
                    conditions.append(FieldCondition(key=key, match=MatchAny(any=value["$in"])))
                elif "$ne" in value:
                    conditions.append(FieldCondition(key=key, match=MatchValue(value=value["$ne"])))
                else:
                    range_value = {op[1:]: val for op, val in value.items() if op in {"$gt", "$gte", "$lt", "$lte"}}
                    if range_value:
                        conditions.append(FieldCondition(key=key, range=Range(**range_value)))
            else:
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
        return Filter(must=conditions) if conditions else None

    def search(self, query_embedding: List[float], top_k: int = 10,
               where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if not getattr(self, "_collection_exists", False):
            return []
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k,
            query_filter=self._translate_where(where),
            with_payload=True,
        )
        results = []
        for point in response.points:
            payload = point.payload or {}
            text = payload.get("text") or payload.get("document") or payload.get("content_preview") or ""
            results.append({
                "id": str(payload.get("original_id") or point.id),
                "text": text,
                "metadata": payload,
                "score": float(point.score),
                "source": payload.get("source") or payload.get("source_file") or "unknown",
            })
        return results

    def delete(self, ids: List[str]) -> None:
        if ids and getattr(self, "_collection_exists", False):
            try:
                from qdrant_client.models import PointIdsList
                selector = PointIdsList(points=[_qdrant_id(point_id) for point_id in ids])
            except Exception:
                selector = {"points": [_qdrant_id(point_id) for point_id in ids]}
            self.client.delete(collection_name=self.collection_name, points_selector=selector)

    def count(self) -> int:
        if not getattr(self, "_collection_exists", False):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def get_all(self) -> Dict[str, Any]:
        if not getattr(self, "_collection_exists", False):
            return {"ids": [], "embeddings": [], "documents": [], "metadatas": []}
        points, _ = self.client.scroll(collection_name=self.collection_name, limit=100000, with_payload=True, with_vectors=True)
        return {
            "ids": [str((point.payload or {}).get("original_id") or point.id) for point in points],
            "embeddings": [point.vector for point in points],
            "documents": [(point.payload or {}).get("text") or (point.payload or {}).get("document") or "" for point in points],
            "metadatas": [point.payload or {} for point in points],
        }

    def health(self) -> Dict[str, Any]:
        try:
            count = self.count()
            status = "ready"
        except Exception as exc:
            count = 0
            status = f"failed: {exc.__class__.__name__}"
        return {
            "active_backend": "qdrant",
            "storage": self.location,
            "collection": self.collection_name,
            "document_count": count,
            "status": status,
        }

    def reset_collection(self) -> None:
        """Delete and recreate this collection, used during embedding-dimension migrations."""
        from qdrant_client.models import Distance, VectorParams
        if getattr(self, "_collection_exists", False):
            self.client.delete_collection(collection_name=self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self._target_embedding_size, distance=Distance.COSINE),
        )
        self._collection_exists = True
