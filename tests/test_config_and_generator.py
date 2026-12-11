import os


def test_invalid_config_is_reported(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE_TOKENS", "0")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "120")
    from app.config import load_config
    config, errors = load_config()
    assert any("CHUNK_SIZE_TOKENS" in error for error in errors)


def test_groq_config_validation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_TO_SIMPLE", "false")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_MAX_TOKENS", "-1")
    from app.config import load_config
    config, errors = load_config()
    assert errors


def test_generator_rejects_unsupported_live_answer(monkeypatch):
    class MockLLM:
        def generate(self, prompt):
            return "The moon is made of green cheese."
    from app.agents.generator_agent import GeneratorAgent
    agent = GeneratorAgent(MockLLM())
    result = agent.generate("What is in the context?", [{"payload":{"source_file":"doc.pdf","page":2,"text":"Qdrant stores vectors."}}])
    assert "Insufficient evidence" in result
