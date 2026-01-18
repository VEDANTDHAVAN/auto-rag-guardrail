"""
Ingestion Agent

Responsibilities:
    - Ingestion raw knowledge sources (documents, code, transcripts, etc.)
    - Convert content into embeddings
    - Persist embeddings into Qdrant via memory_ops

This agent DOES NOT:
    - Perform retrieval
    - Make recommendations
    - Reason about outputs

It is a pure producer of long-term knowledge memory.
"""

from dataclasses import dataclass
from typing import Any, Dict, List

from sentence_transformers import SentenceTransformer

from app.qdrant.collections import RAG_DOCUMENTS
from app.qdrant.memory_ops import upsert_memory


# Data Models
@dataclass
class IngestionItem:
    # Represents a single ingestible unit
    content: str
    metadata: Dict[str, Any]


# Ingestion Agent
class IngestionAgent:
    # Agent responsible for ingesting knowledge into the system.
    def __init__(
        self,
        embedding_model_name: str = "all-mpnet-base-v2",
    ):
        self.model = SentenceTransformer(embedding_model_name)

    def ingest(self, items: List[IngestionItem]) -> List[str]:
        # Ingest a list of items into long-term memory.
        # Returns: List of Qdrant point IDs created.
        point_ids: List[str] = []

        for item in items:
            embedding = self._embed(item.content)
            point_id = upsert_memory(
                collection=RAG_DOCUMENTS,
                vector=embedding,
                payload={
                    "content_preview": item.content[:200],
                    **item.metadata,
                },
            )
            point_ids.append(point_id)

        return point_ids

    def _embed(self, text: str) -> List[float]:
        # Generate embedding for a text input.
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()
