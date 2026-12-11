def test_no_groq_key_smoke(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "simple")
    from app.llms.provider_factory import create_llm
    provider, mode, warning = create_llm()
    assert mode == "simple"
    assert provider.generate("Evidence:\nA grounded fact")


def test_valid_groq_key_is_mocked(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    from app.llms.provider_factory import create_llm
    provider, mode, warning = create_llm()
    assert mode == "groq"
    assert provider.model == "test-model"


def test_normal_health_state():
    from app.health import HealthRegistry
    registry = HealthRegistry()
    registry.set_component("embedding", "ready")
    registry.set_component("reranker", "ready")
    registry.set_component("llm", "ready")
    registry.set_component("vector_db", "ready")
    assert registry.snapshot()["application_state"] == "READY"


def test_degraded_health_state():
    from app.health import HealthRegistry
    registry = HealthRegistry()
    registry.set_component("embedding", "failed", "OSError 1455")
    assert registry.snapshot()["application_state"] == "DEGRADED"
