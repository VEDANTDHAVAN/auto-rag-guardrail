from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional


class BaseVectorStore(ABC):
    @abstractmethod
    def upsert(self, ids: List[str], embeddings: List[List[float]],
               documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 10,
               where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def delete(self, ids: List[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        raise NotImplementedError

    def get_all(self) -> Dict[str, Any]:
        return {"ids": [], "embeddings": [], "documents": [], "metadatas": []}
