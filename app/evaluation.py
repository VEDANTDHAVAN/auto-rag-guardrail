import json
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


def evaluate_retrieval(dataset: List[Dict], retriever) -> Dict:
    hit = mrr_sum = precision = 0.0
    for row in dataset:
        retrieved_payloads = retriever(row["question"])
        retrieved = [
            p.get("payload", {}).get("source_file", "")
            for p in retrieved_payloads
        ]
        hit += hit_rate_at_k(row["expected_sources"], retrieved, row.get("k", 10))
        mrr_sum += mrr(row["expected_sources"], retrieved)
        precision += precision_at_k(row["expected_sources"], retrieved, row.get("k", 10))
    n = max(1, len(dataset))
    return {
        "HitRate@K": hit / n,
        "MRR": mrr_sum / n,
        "Precision@K": precision / n,
        "failure_categories": {"missing_evidence": 0, "wrong_source_retrieval": 0, "unsupported_claims": 0},
    }


def load_dataset(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, list) else data.get("questions", [])
