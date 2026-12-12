import logging
import math
from typing import List

from app.health import health
from app.retrieval import RetrievedItem

logger = logging.getLogger("auto_rag.reranker")


class Reranker:
    def __init__(self, model_name: str, enabled: bool = True):
        self.model_name = model_name
        self.enabled = enabled
        self._model = None
        self.mode = "disabled" if not enabled else "fallback"
        if not enabled:
            health.set_component("reranker", "disabled", "Reranking disabled by configuration")

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if not self.enabled:
            return None
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            self.mode = "cross_encoder"
            health.set_component("reranker", "ready", f"Cross-encoder: {self.model_name}")
            return self._model
        except Exception as exc:
            self.mode = "fallback"
            logger.warning("Reranker unavailable; preserving original ranking: %s", exc.__class__.__name__)
            health.set_component("reranker", "fallback", "Cross-encoder unavailable; original ranking preserved")
            return None

    def rerank(self, query: str, items: List[RetrievedItem]) -> List[RetrievedItem]:
        if not items:
            return items
        model = self._ensure_model()
        if model is None:
            return items
        try:
            pairs = [(query, i.payload.get("text") or i.payload.get("content_preview", "")) for i in items]
            scores = model.predict(pairs)
            for item, score in zip(items, scores):
                raw = float(score)
                item.score = 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, -raw))))
            reranked = sorted(items, key=lambda item: item.score, reverse=True)
            return reranked
        except Exception as exc:
            self.mode = "fallback"
            logger.warning("Reranker inference failed; preserving original ranking: %s", exc.__class__.__name__)
            health.set_component("reranker", "fallback", "Cross-encoder inference failed; original ranking preserved")
            return items
