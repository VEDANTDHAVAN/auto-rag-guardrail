import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Dict, Any, Optional


COMPARISON_TERMS = ("compare", "comparison", "versus", " vs ", "difference", "differences", "across", "between")
MULTI_DOC_TERMS = ("all documents", "each document", "multiple documents", "sources", "reports", "policies")


@dataclass
class RetrievedItem:
    score: float
    payload: Dict[str, Any]
    retriever: str = "dense"


def detect_comparison(query: str) -> bool:
    q = query.lower()
    return any(term in q for term in COMPARISON_TERMS) or any(term in q for term in MULTI_DOC_TERMS)


def decompose_query(query: str) -> List[str]:
    q = query.strip()
    if not detect_comparison(q):
        return [q]

    # Extract explicit entities in a conservative, dependency-free way.
    clauses = re.split(r"\b(?:and|versus|vs\.?)\b|;", q, flags=re.I)
    cleaned = [re.sub(r"^(?:compare|comparison|between)\s+", "", c, flags=re.I).strip(" ?") for c in clauses]
    cleaned = [c for c in cleaned if len(c) >= 3]
    if len(cleaned) >= 2:
        return cleaned

    comparison_match = re.search(r"compare\s+(.+?)\s+(?:and|versus|vs\.?)\s+(.+?)(?:\?|$)", q, flags=re.I)
    if comparison_match:
        left, right = comparison_match.groups()
        attribute_match = re.search(r"(?:in terms of|with respect to|by)\s+(.+)$", right, flags=re.I)
        if attribute_match:
            attribute = attribute_match.group(1)
            left = left.strip()
            right = re.sub(r"\s+(?:in terms of|with respect to|by).+$", "", right, flags=re.I).strip()
            return [f"{left} {attribute}", f"{right} {attribute}"]
        return [f"{left}", f"{right}"]
    return [q]


def deduplicate(items: Iterable[RetrievedItem], key_fields=("chunk_id", "source_file", "page", "text")) -> List[RetrievedItem]:
    seen = set()
    result = []
    for item in items:
        payload = item.payload
        text = payload.get("text") or payload.get("content_preview") or ""
        norm = re.sub(r"\W+", " ", text.lower()).strip()
        key = payload.get("chunk_id") or f"{payload.get('source_file','')}|{payload.get('page','')}|{norm[:240]}"
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


class BM25:
    def __init__(self, documents: Iterable[str]):
        docs = [d.lower() for d in documents]
        self.docs = docs
        self.doc_freq = Counter()
        self.doc_lens = []
        for doc in docs:
            terms = set(re.findall(r"\w+", doc))
            self.doc_freq.update(terms)
            self.doc_lens.append(len(re.findall(r"\w+", doc)))
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))

    def score(self, query: str) -> List[float]:
        query_terms = re.findall(r"\w+", query.lower())
        scores = []
        n = len(self.docs)
        for i, doc in enumerate(self.docs):
            freq = Counter(re.findall(r"\w+", doc))
            score = 0.0
            for term in set(query_terms):
                df = self.doc_freq.get(term, 0)
                idf = 0.0
                if df:
                    idf = __import__("math").log(1 + (n - df + 0.5) / (df + 0.5))
                tf = freq.get(term, 0)
                denom = tf + 1.2 * (1 - 0.75 + 0.75 * self.doc_lens[i] / max(1, self.avgdl))
                if tf:
                    score += idf * tf * 2.2 / denom
            scores.append(score)
        return scores


def reciprocal_rank_fusion(ranks: List[List[RetrievedItem]], k: int = 60,
                           bm25_weight: float = 0.35) -> List[RetrievedItem]:
    fused: Dict[str, float] = {}
    item_by_key: Dict[str, RetrievedItem] = {}
    for rank in ranks:
        weight = bm25_weight if rank and rank[0].retriever == "bm25" else 1.0
        for position, item in enumerate(rank, start=1):
            payload = item.payload
            text = payload.get("text") or payload.get("content_preview") or ""
            key = payload.get("chunk_id") or f"{payload.get('source_file','')}|{payload.get('page','')}|{text[:240]}"
            fused[key] = fused.get(key, 0.0) + weight * (1.0 / (k + position))
            item_by_key[key] = item
    return [item_by_key[key] for key in sorted(fused, key=fused.get, reverse=True)]


def rerank_cross_encoder(query: str, items: List[RetrievedItem], model_name: str,
                         enabled: bool = True) -> List[RetrievedItem]:
    if not enabled or not items:
        return items
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder(model_name)
        pairs = [(query, i.payload.get("text") or i.payload.get("content_preview", "")) for i in items]
        scores = model.predict(pairs)
        for item, score in zip(items, scores):
            item.score = float(score)
        return sorted(items, key=lambda x: x.score, reverse=True)
    except Exception:
        # Reuse dense/BM25 order when model is unavailable; retrieval remains functional.
        return items
