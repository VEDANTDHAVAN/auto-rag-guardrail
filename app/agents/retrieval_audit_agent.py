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
    reranker_mode: str = "disabled"


# Retrieval Audit Agent
class RetrievalAuditAgent:
    def __init__(
        self,
        top_k: int | None = None,
        embedding_model_name: str | None = None,
        similarity_threshold: float = 0.55,
        enable_deduplication: bool = True,
        persist_audit: bool = True,
    ):
        self.embedding_model_name = embedding_model_name or os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        self.model = None
        self.model_error: str | None = None
        self.similarity_threshold = similarity_threshold
        self.enable_deduplication = enable_deduplication
        self.persist_audit = persist_audit
        self.reranker_mode = "disabled"
        self.top_k = top_k
        from app.config import load_config
        config, config_errors = load_config()
        if config_errors:
            raise ValueError("Invalid vector/application configuration: " + "; ".join(config_errors))
        self.candidate_top_k = config.retrieval_top_k
        self.final_top_n = config.rerank_top_n
        self.min_relevance_score = config.min_relevance_score
        self.enable_hybrid_search = config.enable_hybrid_search
        self.hybrid_bm25_weight = config.hybrid_bm25_weight
        self.enable_reranking = config.enable_reranking
        self.reranker_model = config.reranker_model
        if self.top_k is None:
            self.top_k = int(self.final_top_n)
        from app.reranker import Reranker
        self.reranker = Reranker(self.reranker_model, enabled=self.enable_reranking)

        collection_name = (
            os.getenv("QDRANT_COLLECTION", "documents")
            if os.getenv("VECTOR_DB", "chroma").lower() == "qdrant"
            else os.getenv("CHROMA_COLLECTION", "documents")
        )
        self.store = get_vector_store(collection_name=collection_name)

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
            return AuditResult(
                query=query,
                top_k=self.top_k,
                avg_similarity=0.0,
                hallucination_risk=True,
                retrieved_payloads=[],
                model_error=self.model_error,
                reranker_mode="disabled",
            )

        from app.retrieval import (
            BM25,
            RetrievedItem,
            apply_metadata_scope,
            deduplicate_near,
            infer_metadata_scope,
            filter_by_relevance,
            weighted_score_fusion,
        )
        query_vector = self._embed(query)
        dense_results = self.store.search(
            query_embedding=query_vector,
            top_k=self.candidate_top_k,
        )
        dense_items = [
            RetrievedItem(
                score=float(result["score"]),
                payload=result["metadata"] or {"text": result.get("text", "")},
                retriever="dense",
            )
            for result in dense_results
        ]

        if self.enable_hybrid_search:
            corpus = self.store.get_all()
            documents = list(corpus.get("documents", []))
            metadatas = list(corpus.get("metadatas", []))
            bm25 = BM25(documents)
            bm25_scores = bm25.score(query)
            bm25_items = []
            for metadata, text, bm25_score in zip(metadatas, documents, bm25_scores):
                payload = dict(metadata or {})
                payload.setdefault("text", text)
                payload.setdefault("content_preview", text)
                bm25_items.append(RetrievedItem(score=float(bm25_score), payload=payload, retriever="bm25"))
            bm25_items = sorted(bm25_items, key=lambda item: item.score, reverse=True)[: self.candidate_top_k]
            fused = weighted_score_fusion(
                dense_items,
                bm25_items,
                dense_weight=1.0 - self.hybrid_bm25_weight,
            )
        else:
            fused = dense_items

        scoped = list(apply_metadata_scope(fused, infer_metadata_scope(query)))
        deduplicated = deduplicate_near(scoped) if self.enable_deduplication else scoped

        self.reranker.enabled = self.enable_reranking
        reranked = self.reranker.rerank(query, deduplicated)
        self.reranker_mode = self.reranker.mode
        reranked = reranked[: self.final_top_n]
        reranked = filter_by_relevance(reranked, self.min_relevance_score)

        results = reranked
        if not results:
            avg_similarity = 0.0
        else:
            weights = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
            weights = weights[: len(results)]
            avg_similarity = sum(item.score * weight for item, weight in zip(results, weights)) / sum(weights)

        hallucination_risk = avg_similarity < self.similarity_threshold or not results
        retrieved_payloads = [{"score": item.score, "payload": item.payload} for item in results]

        if self.persist_audit:
            self._write_retrieval_trace(query, avg_similarity, hallucination_risk)
            if hallucination_risk:
                self._write_failure(query, avg_similarity)

        return AuditResult(
            query=query,
            top_k=len(results),
            avg_similarity=avg_similarity,
            hallucination_risk=hallucination_risk,
            retrieved_payloads=retrieved_payloads,
            reranker_mode=self.reranker.mode,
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
                "retriever_version": "hybrid-rerank-dedup-v2",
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
                "retriever_version": "hybrid-rerank-dedup-v2",
                "confidence_score": avg_similarity,
            },
        )
