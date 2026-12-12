from app.retrieval import (
    decompose_query,
    deduplicate,
    reciprocal_rank_fusion,
    BM25,
    RetrievedItem,
    weighted_score_fusion,
    infer_metadata_scope,
    apply_metadata_scope,
    deduplicate_near,
    filter_by_relevance,
)
from app.grounding import grounded_check, format_cited_answer


def test_comparison_decomposition():
    parts = decompose_query("Compare Alpha and Beta in terms of battery life")
    assert len(parts) >= 2
    assert any("Alpha" in p for p in parts)
    assert any("Beta" in p for p in parts)


def test_dense_document_dominance_regression():
    items = [
        RetrievedItem(0.99, {"chunk_id":"a","source_file":"alpha.pdf","text":"alpha evidence"}),
        RetrievedItem(0.98, {"chunk_id":"b","source_file":"alpha.pdf","text":"alpha duplicate"}),
        RetrievedItem(0.80, {"chunk_id":"c","source_file":"beta.pdf","text":"beta evidence"}),
    ]
    result = deduplicate(items)
    assert len(result) == 3
    assert {x.payload["source_file"] for x in result} == {"alpha.pdf", "beta.pdf"}


def test_bm25_fusion():
    bm25 = BM25(["qdrant vector database", "hallucination retrieval evidence"])
    scores = bm25.score("qdrant vector")
    assert scores[0] > scores[1]


def test_grounding_and_citation():
    payloads = [{"payload":{"source_file":"qdrant.pdf","page":3,"text":"Qdrant stores vector embeddings."}}]
    answer = format_cited_answer("What does Qdrant store?", payloads)
    assert "qdrant.pdf" in answer and "p. 3" in answer
    supported, unsupported = grounded_check(answer, payloads)
    assert supported


def test_weighted_score_fusion():
    items = [
        RetrievedItem(0.9, {"chunk_id":"a","source_file":"alpha.pdf","text":"alpha evidence"}),
        RetrievedItem(0.85, {"chunk_id":"b","source_file":"alpha.pdf","text":"alpha duplicate"}),
        RetrievedItem(0.75, {"chunk_id":"c","source_file":"beta.pdf","text":"beta evidence"}),
    ]
    result = weighted_score_fusion(items)
    assert len(result) == 3
    assert result[0].score > result[1].score > result[2].score


def test_weighted_fusion_combines_normalized_scores():
    dense = [RetrievedItem(0.8, {"chunk_id": "a", "text": "a"}, "dense")]
    bm25 = [RetrievedItem(4.0, {"chunk_id": "b", "text": "b"}, "bm25")]
    result = weighted_score_fusion(dense, bm25, dense_weight=0.6)
    assert [item.payload["chunk_id"] for item in result] == ["a", "b"]


def test_metadata_scope_fallback():
    item = RetrievedItem(0.9, {"chunk_id":"a","source_file":"alpha.pdf","text":"alpha evidence"})
    scope = infer_metadata_scope(item)
    assert scope == {"source_file": "alpha.pdf"}
    applied = apply_metadata_scope(item, scope)
    assert applied.payload["source_file"] == "alpha.pdf"


def test_metadata_scope_falls_back_when_filter_matches_nothing():
    items = [RetrievedItem(0.7, {"source_file": "qdrant.pdf", "text": "Qdrant"})]
    scope = infer_metadata_scope("show rag_halucination.pdf page 2")
    assert apply_metadata_scope(items, scope) == items


def test_deduplicate_near():
    items = [
        RetrievedItem(0.9, {"chunk_id":"a","source_file":"alpha.pdf","text":"alpha evidence"}),
        RetrievedItem(0.88, {"chunk_id":"a","source_file":"alpha.pdf","text":"alpha evidence similar"}),
        RetrievedItem(0.75, {"chunk_id":"b","source_file":"beta.pdf","text":"beta evidence"}),
    ]
    result = deduplicate_near(items, threshold=0.85)
    assert len(result) == 2
    assert {x.payload["source_file"] for x in result} == {"alpha.pdf", "beta.pdf"}


def test_near_duplicate_deduplication():
    items = [
        RetrievedItem(0.9, {"chunk_id": "a", "text": "This is the same evidence sentence."}),
        RetrievedItem(0.8, {"chunk_id": "b", "text": "This is the same evidence sentence!"}),
    ]
    assert len(deduplicate_near(items, similarity_threshold=0.9)) == 1


def test_relevance_threshold_removes_low_score_context():
    items = [RetrievedItem(0.8, {"text": "keep"}), RetrievedItem(0.2, {"text": "drop"})]
    assert [item.payload["text"] for item in filter_by_relevance(items, 0.5)] == ["keep"]
