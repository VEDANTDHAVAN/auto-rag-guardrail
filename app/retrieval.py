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
    """Backward-compatible wrapper around the lazy, failure-safe reranker."""
    from app.reranker import Reranker
    return Reranker(model_name=model_name, enabled=enabled).rerank(query, items)


def normalize_scores(items: Iterable[RetrievedItem]) -> List[RetrievedItem]:
    items = list(items)
    if not items:
        return []
    values = [float(item.score) for item in items]
    low, high = min(values), max(values)
    span = high - low
    for item, value in zip(items, values):
        item.score = 1.0 if span == 0 and value > 0 else (value - low) / span if span else 0.0
    return items


def weighted_score_fusion(
    dense_items: Iterable[RetrievedItem],
    bm25_items: Iterable[RetrievedItem] | None = None,
    dense_weight: float = 0.65,
) -> List[RetrievedItem]:
    dense = normalize_scores(dense_items)
    bm25 = normalize_scores(bm25_items) if bm25_items is not None else []
    bm25_weight = max(0.0, min(1.0, 1.0 - dense_weight))
    fused: Dict[str, float] = {}
    item_by_key: Dict[str, RetrievedItem] = {}
    for item in dense:
        key = item.payload.get("chunk_id") or item.payload.get("text", "")[:240]
        fused[key] = fused.get(key, 0.0) + dense_weight * item.score
        item_by_key[key] = item
    for item in bm25:
        key = item.payload.get("chunk_id") or item.payload.get("text", "")[:240]
        fused[key] = fused.get(key, 0.0) + bm25_weight * item.score
        item_by_key[key] = item
    result = []
    for key in sorted(fused, key=fused.get, reverse=True):
        item = item_by_key[key]
        item.score = float(fused[key])
        result.append(item)
    return result


def infer_metadata_scope(query: str) -> Dict[str, Any]:
    if hasattr(query, "payload"):
        payload = query.payload
        scope = {}
        source = payload.get("source_file") or payload.get("source")
        if source:
            scope["source_file"] = str(source)
        return scope
    scope: Dict[str, Any] = {}
    q = query.lower()
    filename_match = re.search(r"([a-z0-9_-]+(?:\.pdf|\.wav|\.png|\.jpg|\.mp[34]))", q)
    if filename_match:
        scope["source_file"] = filename_match.group(1)
    elif "qdrant" in q:
        scope["source_hint"] = "qdrant"
    elif "hallucination" in q or "lettucedetect" in q:
        scope["source_hint"] = "hallucination"
    page_match = re.search(r"(?:page|pages?)\s+(\d+(?:\s*(?:-|to|,)\s*\d+)*)", q)
    if page_match:
        scope["page_hint"] = page_match.group(1)
    section_match = re.search(r"(?:section|chapter)\s+[\"']?([a-z0-9 -]+)", q)
    if section_match:
        scope["section"] = section_match.group(1).strip(" .?\"")
    return scope


def apply_metadata_scope(items: Iterable[RetrievedItem] | RetrievedItem, scope: Dict[str, Any]):
    if hasattr(items, "payload"):
        return items
    if not scope:
        return list(items)
    filtered = []
    original = list(items)
    for item in original:
        payload = item.payload
        source = str(payload.get("source_file") or payload.get("source") or "").lower()
        page = str(payload.get("page", ""))
        section = str(payload.get("section_heading") or "").lower()
        ok = True
        if scope.get("source_file"):
            ok = ok and scope["source_file"].lower() in source
        if scope.get("source_hint"):
            ok = ok and scope["source_hint"] in source
        if scope.get("page_hint"):
            numbers = [int(n) for n in re.findall(r"\d+", scope["page_hint"])]
            if page.isdigit():
                ok = ok and int(page) in numbers
        if scope.get("section"):
            ok = ok and scope["section"] in section
        if ok:
            filtered.append(item)
    return filtered or original


def content_hash(text: str) -> str:
    import hashlib
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def deduplicate_near(items: Iterable[RetrievedItem], similarity_threshold: float = 0.92, threshold: float | None = None) -> List[RetrievedItem]:
    """Remove exact and near-duplicate chunks, preferring the richest metadata."""
    if threshold is not None:
        similarity_threshold = threshold
    from difflib import SequenceMatcher

    kept: List[RetrievedItem] = []
    seen_hashes = set()
    seen_chunk_ids = set()
    for item in items:
        payload = item.payload
        chunk_id = payload.get("chunk_id")
        if chunk_id and str(chunk_id) in seen_chunk_ids:
            continue
        text = payload.get("text") or payload.get("content_preview") or ""
        digest = content_hash(text)
        if digest in seen_hashes:
            continue
        duplicate_index = None
        for index, existing in enumerate(kept):
            existing_payload = existing.payload
            existing_text = existing_payload.get("text") or existing_payload.get("content_preview") or ""
            if SequenceMatcher(None, text[:1000].lower(), existing_text[:1000].lower()).ratio() >= similarity_threshold:
                duplicate_index = index
                break
        if duplicate_index is not None:
            existing = kept[duplicate_index]
            if len(payload) > len(existing.payload):
                kept[duplicate_index] = item
            continue
        seen_hashes.add(digest)
        if chunk_id:
            seen_chunk_ids.add(str(chunk_id))
        kept.append(item)
    return kept


def filter_by_relevance(items: Iterable[RetrievedItem], threshold: float) -> List[RetrievedItem]:
    if threshold <= 0:
        return list(items)
    return [item for item in items if item.score >= threshold]
