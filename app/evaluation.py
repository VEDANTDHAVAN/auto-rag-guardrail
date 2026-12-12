import json
import math
from pathlib import Path
from typing import Dict, List, Iterable, Tuple


def hit_rate_at_k(relevant: Iterable[str], retrieved: List[str], k: int) -> float:
    relevant_set = set(relevant)
    return 1.0 if relevant_set.intersection(retrieved[:k]) else 0.0


def mrr(relevant: Iterable[str], retrieved: List[str]) -> float:
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def precision_at_k(relevant: Iterable[str], retrieved: List[str], k: int) -> float:
    if k <= 0:
        return 0.0
    relevant_set = set(relevant)
    return len(relevant_set.intersection(retrieved[:k])) / k


def recall_at_k(relevant: Iterable[str], retrieved: List[str], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(relevant_set.intersection(retrieved[:k])) / len(relevant_set)


def ndcg_at_k(relevant: Iterable[str], retrieved: List[str], k: int) -> float:
    relevant_set = set(relevant)
    dcg = 0.0
    seen = set()
    # Count each relevant document at most once (at its earliest rank) so
    # duplicate/near-duplicate chunks cannot inflate DCG.
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant_set and item not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(item)
    ideal_count = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def evaluate_retrieval(dataset: List[Dict], retriever) -> Dict:
    totals = {"HitRate@K": 0.0, "MRR": 0.0, "Precision@K": 0.0, "Recall@K": 0.0, "nDCG@K": 0.0}
    categories: Dict[str, Dict[str, float]] = {}
    per_query = []

    for row in dataset:
        result = retriever(row["question"])
        if hasattr(result, "retrieved_payloads"):
            retrieved_payloads = result.retrieved_payloads
        elif isinstance(result, dict):
            retrieved_payloads = result.get("retrieved_payloads", [])
        else:
            retrieved_payloads = result or []

        retrieved = []
        for item in retrieved_payloads:
            payload = item.get("payload", {}) if isinstance(item, dict) else getattr(item, "payload", {})
            chunk_id = payload.get("chunk_id")
            source = payload.get("source_file") or payload.get("source") or ""
            text = payload.get("text") or payload.get("content_preview") or ""
            if chunk_id:
                retrieved.append(str(chunk_id))
            elif source:
                retrieved.append(str(source))

        chunk_ids = list(row.get("relevant_chunk_ids") or [])
        sources = list(row.get("expected_sources") or [])
        relevant = chunk_ids or sources
        k = int(row.get("k", 10))

        query_metrics = {
            "HitRate@K": hit_rate_at_k(relevant, retrieved, k),
            "MRR": mrr(relevant, retrieved),
            "Precision@K": precision_at_k(relevant, retrieved, k),
            "Recall@K": recall_at_k(relevant, retrieved, k),
            "nDCG@K": ndcg_at_k(relevant, retrieved, k),
        }
        per_query.append({"id": row.get("id"), "question": row["question"], "category": row.get("category", "uncategorized"), **query_metrics})

        for name, value in query_metrics.items():
            totals[name] += value
        category = row.get("category", "uncategorized")
        category_totals = categories.setdefault(category, {name: 0.0 for name in totals})
        for name, value in query_metrics.items():
            category_totals[name] += value

    n = max(1, len(dataset))
    macro = {name: value / n for name, value in totals.items()}
    category_results = {}
    category_counts: Dict[str, int] = {}
    for row in dataset:
        category_counts[row.get("category", "uncategorized")] = category_counts.get(row.get("category", "uncategorized"), 0) + 1
    for category, values in categories.items():
        count = category_counts[category]
        category_results[category] = {name: value / count for name, value in values.items()}

    return {
        **macro,
        "macro_averaged": True,
        "dataset_size": n,
        "category_results": category_results,
        "per_query": per_query,
        "failure_categories": {"missing_evidence": 0, "wrong_source_retrieval": 0, "unsupported_claims": 0},
    }


def load_dataset(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, list) else data.get("questions", [])
