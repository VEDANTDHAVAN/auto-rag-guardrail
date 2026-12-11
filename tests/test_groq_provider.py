from types import SimpleNamespace

import pytest

from app.llms.groq_provider import GroqProvider, GroqProviderError


def response(text):
    message = SimpleNamespace(content=text)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


def test_groq_success():
    class Client:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response("Grounded answer")))
    provider = GroqProvider("test-key", "test-model", client=Client())
    assert provider.generate("prompt") == "Grounded answer"


def test_groq_malformed_response():
    class Client:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(choices=[])))
    provider = GroqProvider("test-key", "test-model", client=Client())
    with pytest.raises(GroqProviderError, match="Malformed"):
        provider.generate("prompt")


@pytest.mark.parametrize("status,text,match", [
    (401, "invalid api key", "authentication"),
    (429, "rate limit", "rate limit"),
])
def test_groq_auth_and_rate_limit(status, text, match):
    class Error(Exception):
        status_code = status
        def __init__(self): super().__init__(text)
    def create(**kwargs): raise Error()
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = GroqProvider("test-key", "test-model", client=client, max_retries=0)
    with pytest.raises(GroqProviderError, match=match):
        provider.generate("prompt")


def test_groq_timeout(monkeypatch):
    class TimeoutError(Exception):
        def __init__(self): super().__init__("request timeout")
    def create(**kwargs): raise TimeoutError()
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = GroqProvider("test-key", "test-model", client=client, max_retries=0)
    with pytest.raises(GroqProviderError, match="network"):
        provider.generate("prompt")


def test_missing_key_fallback(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_TO_SIMPLE", "true")
    from app.llms.provider_factory import create_llm
    provider, mode, warning = create_llm()
    assert mode == "simple"
    assert warning
