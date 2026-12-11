import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("sentence_transformers")

import app.agents.retrieval_audit_agent as retrieval_module
import app.agents.domain_classifier as domain_module


def test_retrieval_model_load_failure_returns_safe_result(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError(1455, "The paging file is too small")

    monkeypatch.setattr(retrieval_module, "SentenceTransformer", unavailable)
    agent = retrieval_module.RetrievalAuditAgent()
    result = agent.audit("A query")

    assert result.hallucination_risk
    assert result.retrieved_payloads == []
    assert result.model_error


def test_domain_model_load_failure_falls_back_to_general(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError(1455, "The paging file is too small")

    monkeypatch.setattr(domain_module, "SentenceTransformer", unavailable)
    classifier = domain_module.DomainClassifier()
    result = classifier.classify("A query")

    assert result.domain == "general"
    assert result.confidence == 0.0
