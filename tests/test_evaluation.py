from app.evaluation import (
    hit_rate_at_k,
    mrr,
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    evaluate_retrieval,
)


def test_retrieval_metrics():
    relevant = {"b.pdf", "c.pdf"}
    retrieved = ["a.pdf", "b.pdf", "c.pdf"]
    assert hit_rate_at_k(relevant, retrieved, 3) == 1.0
    assert mrr(relevant, retrieved) == 0.5
    assert precision_at_k(relevant, retrieved, 3) == 2 / 3
    assert recall_at_k(relevant, retrieved, 3) == 1.0
    assert ndcg_at_k(relevant, retrieved, 3) == 0.6934264036172708


def test_recall_and_ndcg():
    relevant = {"b.pdf", "c.pdf"}
    retrieved = ["a.pdf", "b.pdf", "c.pdf"]
    assert recall_at_k(relevant, retrieved, 3) == 1.0
    assert ndcg_at_k(relevant, retrieved, 3) > 0.5


def test_macro_chunk_id_evaluation():
    dataset = [{
        "id": "q1",
        "question": "test",
        "category": "single_fact",
        "relevant_chunk_ids": ["chunk-b"],
        "k": 2,
    }]

    def retriever(query):
        return [{"payload": {"chunk_id": "chunk-b"}}, {"payload": {"chunk_id": "other"}}]

    report = evaluate_retrieval(dataset, retriever)
    assert report["HitRate@K"] == 1.0
    assert report["Precision@K"] == 0.5
    assert report["macro_averaged"] is True


def test_evaluation_dataset_is_representative_and_versioned():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "evaluation" / "dataset.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert len(rows) >= 30
    categories = {row["category"] for row in rows}
    assert {"single_fact", "multi_hop", "multi_document_comparison", "absent_answer", "ambiguous_entity"}.issubset(categories)
    for row in rows:
        assert row["question"]
        assert row["expected_answer"]
        assert "relevant_chunk_ids" in row
        assert row["category"]
