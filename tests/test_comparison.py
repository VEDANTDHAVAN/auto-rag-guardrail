from app.comparison import build_evidence_table, synthesize_comparison, normalize_value, extract_entities


def test_ten_document_comparison_entities_cited():
    entities = [f"company{i}" for i in range(10)]
    groups = {}
    for i, entity in enumerate(entities):
        groups[entity] = [{"payload":{"source_file":f"company{i}.pdf","page":i+1,"text":"normalized revenue 10 million"}}]
    table = build_evidence_table(entities, groups, "revenue")
    answer = synthesize_comparison(table)
    assert len(table["entities"]) == 10
    assert not table["missing_evidence"]
    for i in range(10):
        assert f"company{i}.pdf" in answer


def test_missing_entity_reported_explicitly():
    table = build_evidence_table(["Alpha", "Beta"], {"Alpha":[{"payload":{"source_file":"alpha.pdf","page":1,"text":"value 5"}}]})
    answer = synthesize_comparison(table)
    assert "Beta" in answer and "Evidence missing" in answer


def test_normalization_and_entity_extraction():
    assert normalize_value("  10   Million. ") == "10 million"
    entities = extract_entities("Compare Alpha and Beta")
    assert set(entities) >= {"alpha", "beta"}
