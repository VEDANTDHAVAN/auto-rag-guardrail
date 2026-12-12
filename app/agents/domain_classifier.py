# pyright: reportUndefinedVariable=false
"""
DomainClassifier Agent

Responsibilities:
    - Classify a user query into one of the 8 supported misinformation domains.
    - Use embedding similarity search over DOMAIN_EXAMPLES in Qdrant.
    - Return traceable evidence for explainability.
"""

from dataclasses import dataclass
from typing import Any, Dict, List

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

import os
from app.vectorstores.factory import get_vector_store
from app.qdrant.collections import DOMAIN_EXAMPLES
from app.health import health, WINDOWS_MEMORY_REMEDIATION


@dataclass
class DomainPrediction:
    domain: str
    confidence: float
    evidence: List[Dict[str, Any]]  # matched seeds
    raw_scores: List[Dict[str, Any]]


class DomainClassifier:
    def __init__(
        self,
        top_k: int = 5,
        model_name: str | None = None,
        min_confidence: float = 0.4,  # below this, fallback to "general"
    ):
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        self.model = None
        self.model_error: str | None = None
        name = os.getenv("QDRANT_COLLECTION", "documents") if os.getenv("VECTOR_DB", "chroma").lower() == "qdrant" else os.getenv("CHROMA_COLLECTION", "documents")
        self.store = get_vector_store(collection_name=name)
        self.top_k = top_k
        self.min_confidence = min_confidence

    def _ensure_model(self):
        if self.model is not None:
            return self.model
        if SentenceTransformer is None:
            exc = RuntimeError("SentenceTransformer dependency unavailable")
            self.model_error = str(exc)
            health.set_component("embedding", "failed", f"{exc.__class__.__name__}: {WINDOWS_MEMORY_REMEDIATION}")
            return None
        try:
            self.model = SentenceTransformer(self.model_name)
            health.set_component("embedding", "ready", "SentenceTransformer initialized")
            return self.model
        except Exception as exc:
            self.model = None
            self.model_error = str(exc)
            health.set_component("embedding", "failed", f"{exc.__class__.__name__}: {WINDOWS_MEMORY_REMEDIATION}")
            return None

    def classify(self, text: str) -> DomainPrediction:
        self._ensure_model()
        if self.model is None:
            return DomainPrediction(
                domain="general",
                confidence=0.0,
                evidence=[{"score": 0.0, "seed_text": f"Embedding unavailable: {self.model_error}"}],
                raw_scores=[],
            )

        vector = self.model.encode(text, normalize_embeddings=True).tolist()

        results = self.store.search(query_embedding=vector, top_k=self.top_k)

        if not results:
            return DomainPrediction(
                domain="general",
                confidence=0.0,
                evidence=[],
                raw_scores=[],
            )

        score_by_domain = {}
        evidences = {}
        raw_scores = []

        for r in results:
            payload = r["metadata"]
            d = payload.get("domain", "general")
            score = r["score"]

            raw_scores.append(
                {
                    "domain": d,
                    "score": score,
                    "seed_text": payload.get("seed_text") or r["text"],
                }
            )

            score_by_domain.setdefault(d, [])
            evidences.setdefault(d, [])

            score_by_domain[d].append(score)
            evidences[d].append(
                {
                    "score": score,
                    "seed_text": payload.get("seed_text") or r["text"],
                }
            )

        avg_scores = {
            d: sum(scores) / len(scores) for d, scores in score_by_domain.items()
        }

        best_domain = max(avg_scores, key=avg_scores.get)
        best_confidence = avg_scores[best_domain]

        if best_confidence < self.min_confidence:
            best_domain = "general"

        return DomainPrediction(
            domain=best_domain,
            confidence=best_confidence,
            evidence=evidences.get(best_domain, []),
            raw_scores=raw_scores,
        )
