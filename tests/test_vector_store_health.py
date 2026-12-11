import os


def test_api_health_uses_vector_store(monkeypatch, tmp_path):
    chromadb = __import__("importlib").util.find_spec("chromadb")
    if chromadb is None:
        import pytest
        pytest.skip("chromadb not installed")

    monkeypatch.setenv("VECTOR_DB", "chroma")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION", "health_collection")

    from app.api import app
    from fastapi.testclient import TestClient
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert "vector_store" in payload
    assert payload["vector_store"]["active_backend"] == "chroma"
