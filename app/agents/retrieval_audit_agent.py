# pyright: reportUndefinedVariable=false
"""
Retrieval Audit Agent

Responsibilities:
    - Retrieve context from rag_documents
    - Evaluate similarity confidence
    - Detect hallucination / low-evidence risk
    - Persist audit traces and failures into Qdrant

This agent does not generate answers.
"""

import os
from dataclasses import dataclass
from typing import Any, Dict, List

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

from app.vectorstores.factory import get_vector_store
from app.qdrant.collections import (
    RAG_DOCUMENTS,
    RAG_FAILURES,
    RETRIEVAL_TRACES,
)
from app.qdrant.memory_ops import upsert_memory
from app.health import health, WINDOWS_MEMORY_REMEDIATION


# Data Models
@dataclass
class AuditResult:
    query: str
    avg_similarity: float
    top_k: int
    hallucination_risk: bool
    retrieved_payloads: List[Dict[str, Any]]
    model_error: str | None = None


# Retrieval Audit Agent
class RetrievalAuditAgent:
    def __init__(
        self,
        top_k: int = 7,
        embedding_model_name: str = "all-mpnet-base-v2",
        similarity_threshold: float = 0.55,
    ):
        self.embedding_model_name = embedding_model_name
        self.model = None
        self.model_error: str | None = None
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        from app.config import load_config
        config, config_errors = load_config()
        if config_errors:
            raise ValueError("Invalid vector/application configuration: " + "; ".join(config_errors))
        self.store = get_vector_store(collection_name=os.getenv("QDRANT_COLLECTION", "documents") if os.getenv("VECTOR_DB", "chroma").lower() == "qdrant" else os.getenv("CHROMA_COLLECTION", "documents"))

        # The model is optional at startup. If loading exhausts Windows virtual memory,
        # retrieval refuses safely instead of crashing the UI/process.

    def _ensure_model(self):
        if self.model is not None:
            return self.model
        if SentenceTransformer is None:
            exc = RuntimeError("SentenceTransformer dependency unavailable")
            self.model_error = str(exc)
            health.set_component("embedding", "failed", f"{exc.__class__.__name__}: {WINDOWS_MEMORY_REMEDIATION}")
            return None
        try:
            self.model = SentenceTransformer(self.embedding_model_name, device="cpu")
            if self.model.get_sentence_embedding_dimension() != 768:
                raise RuntimeError("Embedding dimension mismatch")
            health.set_component("embedding", "ready", "SentenceTransformer initialized")
            return self.model
        except Exception as exc:
            self.model = None
            self.model_error = str(exc)
            health.set_component("embedding", "failed", f"{exc.__class__.__name__}: {WINDOWS_MEMORY_REMEDIATION}")
            return None

    def audit(self, query: str) -> AuditResult:
        self._ensure_model()
        if self.model is None:
            result = AuditResult(
                query=query,
                top_k=self.top_k,
                avg_similarity=0.0,
                hallucination_risk=True,
                retrieved_payloads=[],
                model_error=self.model_error,
            )
            return result

        query_vector = self._embed(query)

        normalized = self.store.search(query_embedding=query_vector, top_k=self.top_k)
        results = normalized

        if not results:
            avg_similarity = 0.0
        else:
            # Top-heavy weighted similarity
            weights = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
            weights = weights[: len(results)]

            weighted_sum = sum(r["score"] * w for r, w in zip(results, weights))
            avg_similarity = weighted_sum / sum(weights)

        hallucination_risk = avg_similarity < self.similarity_threshold

        retrieved_payloads = [{"score": r["score"], "payload": r["metadata"]} for r in results]

        # Persist audit trace
        self._write_retrieval_trace(
            query=query,
            avg_similarity=avg_similarity,
            hallucination_risk=hallucination_risk,
        )

        # Persist failure if needed
        if hallucination_risk:
            self._write_failure(
                query=query,
                avg_similarity=avg_similarity,
            )

        return AuditResult(
            query=query,
            top_k=self.top_k,
            avg_similarity=avg_similarity,
            hallucination_risk=hallucination_risk,
            retrieved_payloads=retrieved_payloads,
        )

    def audit_comparison(self, query: str) -> Dict[str, AuditResult]:
        """Decompose comparison questions and retrieve evidence per sub-query."""
        from app.retrieval import decompose_query, deduplicate, RetrievedItem

        grouped: Dict[str, AuditResult] = {}
        for subquery in decompose_query(query):
            result = self.audit(subquery)
            unique = deduplicate([
                RetrievedItem(item["score"], item["payload"])
                for item in result.retrieved_payloads
            ])
            result.retrieved_payloads = [
                {"score": item.score, "payload": item.payload} for item in unique
            ]
            grouped[subquery] = result
        return grouped

    def _embed(self, text: str) -> List[float]:
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def _write_retrieval_trace(
        self,
        query: str,
        avg_similarity: float,
        hallucination_risk: bool,
    ):
        upsert_memory(
            collection=RETRIEVAL_TRACES,
            vector=self._embed(query),
            payload={
                "query_text": query,
                "avg_similarity_score": avg_similarity,
                "confidence_score": avg_similarity,
                "hallucination_flag": hallucination_risk,
                "retriever_version": "baseline-v1",
            },
        )

    def _write_failure(
        self,
        query: str,
        avg_similarity: float,
    ):
        upsert_memory(
            collection=RAG_FAILURES,
            vector=self._embed(query),
            payload={
                "query_text": query,
                "severity": "high",
                "failure_type": "low_evidence",
                "resolution_status": "open",
                "root_cause": (
                    "Low semantic similarity between query and retrieved context"
                ),
                "retriever_version": "baseline-v1",
                "confidence_score": avg_similarity,
            },
        )
