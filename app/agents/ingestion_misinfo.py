from dataclasses import dataclass
from typing import Dict, Any, List
from sentence_transformers import SentenceTransformer
from app.qdrant.collections import MISINFO_KB
from app.qdrant.memory_ops import upsert_memory

@dataclass
class MisinfoItem:
    content: str
    domain: str
    severity: str
    metadata: Dict[str, Any]

class MisinfoIngestionAgent:
    def __init__(self, model_name=None):
        import os
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.model = SentenceTransformer(self.model_name)

    def ingest(self, samples: List[MisinfoItem]):
        ids = []
        for s in samples:
            vector = self.model.encode(s.content, normalize_embeddings=True).tolist()
            point_id = upsert_memory(
                collection=MISINFO_KB,
                vector=vector,
                payload={
                    "content": s.content,
                    "domain": s.domain,
                    "severity": s.severity,
                    **s.metadata,
                }
            )
            ids.append(point_id)
        return ids
