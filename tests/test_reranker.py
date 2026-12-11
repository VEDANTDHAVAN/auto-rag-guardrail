from app.reranker import Reranker
from app.retrieval import RetrievedItem


def test_reranker_disabled_preserves_order():
    reranker = Reranker("unused", enabled=False)
    items = [RetrievedItem(0.9, {"text":"A"}), RetrievedItem(0.8, {"text":"B"})]
    assert reranker.rerank("query", items) == items
    assert reranker.mode == "disabled"


def test_reranker_missing_dependency_preserves_order(monkeypatch):
    reranker = Reranker("missing")
    import builtins
    original_import = builtins.__import__
    def blocked(name, *args, **kwargs):
        if name == "sentence_transformers": raise ImportError("missing")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", blocked)
    items = [RetrievedItem(0.9, {"text":"A"}), RetrievedItem(0.8, {"text":"B"})]
    assert reranker.rerank("query", items) == items
    assert reranker.mode == "fallback"


def test_reranker_download_failure_preserves_order(monkeypatch):
    reranker = Reranker("download-fails")
    import sys, types
    module = types.ModuleType("sentence_transformers")
    class CrossEncoder:
        def __init__(self, name): raise OSError("download failed")
    module.CrossEncoder = CrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    items = [RetrievedItem(0.9, {"text":"A"}), RetrievedItem(0.8, {"text":"B"})]
    assert reranker.rerank("query", items) == items
    assert reranker.mode == "fallback"


def test_reranker_success(monkeypatch):
    reranker = Reranker("success")
    import sys, types
    module = types.ModuleType("sentence_transformers")
    class CrossEncoder:
        def __init__(self, name): pass
        def predict(self, pairs): return [0.1, 0.9]
    module.CrossEncoder = CrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    items = [RetrievedItem(0.9, {"text":"A"}), RetrievedItem(0.8, {"text":"B"})]
    result = reranker.rerank("query", items)
    assert result[0].payload["text"] == "B"
    assert reranker.mode == "cross_encoder"
