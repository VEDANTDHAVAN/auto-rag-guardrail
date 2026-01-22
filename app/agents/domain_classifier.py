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

from sentence_transformers import SentenceTransformer

from app.qdrant.client import get_qdrant_client
from app.qdrant.collections import DOMAIN_EXAMPLES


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
        model_name: str = "all-mpnet-base-v2",
        min_confidence: float = 0.55,  # below this, fallback to "general"
    ):
        self.model = SentenceTransformer(model_name)
        self.client = get_qdrant_client()
        self.top_k = top_k
        self.min_confidence = min_confidence

    def classify(self, text: str) -> DomainPrediction:
        vector = self.model.encode(text, normalize_embeddings=True).tolist()

        response = self.client.query_points(
            collection_name=DOMAIN_EXAMPLES,
            query=vector,
            limit=self.top_k,
            with_payload=True,
        )

        results = response.points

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
            d = r.payload.get("domain", "general")
            score = r.score

            raw_scores.append(
                {
                    "domain": d,
                    "score": score,
                    "seed_text": r.payload.get("seed_text"),
                }
            )

            score_by_domain.setdefault(d, [])
            evidences.setdefault(d, [])

            score_by_domain[d].append(score)
            evidences[d].append(
                {
                    "score": score,
                    "seed_text": r.payload.get("seed_text"),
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
