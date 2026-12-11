import pytest


def test_vector_config_defaults(monkeypatch):
    monkeypatch.delenv("VECTOR_DB", raising=False)
    monkeypatch.delenv("CHROMA_PATH", raising=False)
    monkeypatch.delenv("QDRANT_PATH", raising=False)
    from app.config import load_config
    config, errors = load_config()
    assert not errors
    assert config.vector_db == "chroma"


def test_invalid_vector_backend_config(monkeypatch):
    monkeypatch.setenv("VECTOR_DB", "milvus")
    from app.config import load_config
    config, errors = load_config()
    assert any("Unsupported VECTOR_DB" in error for error in errors)
