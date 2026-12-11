from app.retrieval import decompose_query, deduplicate, reciprocal_rank_fusion, BM25, RetrievedItem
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
