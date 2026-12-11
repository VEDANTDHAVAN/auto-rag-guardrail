from app.evaluation import hit_rate_at_k, mrr, precision_at_k


def test_retrieval_metrics():
    relevant = {"b.pdf", "c.pdf"}
    retrieved = ["a.pdf", "b.pdf", "c.pdf"]
    assert hit_rate_at_k(relevant, retrieved, 3) == 1.0
    assert mrr(relevant, retrieved) == 0.5
    assert precision_at_k(relevant, retrieved, 3) == 2/3
