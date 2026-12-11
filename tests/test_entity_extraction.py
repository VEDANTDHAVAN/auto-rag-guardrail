from app.entity_extraction import HeuristicEntityExtractor, LLMEntityExtractor, EntityExtractorManager


def test_multi_entity_alias_deduplication():
    rows = [{"name":"Microsoft", "aliases":["Microsoft", "MS"]}, {"name":"Alphabet", "aliases":["Alphabet"]}, {"name":"Microsoft", "aliases":["MS"]}]
    manager = EntityExtractorManager()
    from app.entity_extraction import deduplicate_entity_rows
    result = deduplicate_entity_rows(rows)
    assert [r["name"] for r in result] == ["microsoft", "alphabet"]
    assert set(result[0]["aliases"]) >= {"Microsoft", "MS"}


def test_llm_backend_success():
    class MockLLM:
        def generate(self, prompt):
            return '[{"name":"Acme Corp","aliases":["Acme","Acme Corp"]},{"name":"Beta Inc","aliases":["Beta"]}]'
    result = EntityExtractorManager(MockLLM(), True).extract("Compare Acme and Beta")
    assert [r["name"] for r in result] == ["acme corp", "beta inc"]


def test_llm_backend_malformed_falls_back():
    class BadLLM:
        def generate(self, prompt): return "not json"
    result = EntityExtractorManager(BadLLM(), True).extract("Compare Alpha and Beta")
    assert [r["name"] for r in result] == ["alpha", "beta"]


def test_missing_entities_fallback():
    result = HeuristicEntityExtractor().extract("Summarize this report")
    assert isinstance(result, list)
