import time
from typing import Optional

from app.llms.base import BaseLLM


class GroqProviderError(RuntimeError):
    pass


class GroqProvider(BaseLLM):
    def __init__(self, api_key: str, model: str, temperature: float = 0.1,
                 max_tokens: int = 512, timeout_seconds: float = 30.0,
                 max_retries: int = 2, client=None):
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = client
        self.last_error: Optional[str] = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise GroqProviderError("GROQ_API_KEY is missing")
        try:
            from groq import Groq
            self._client = Groq(api_key=self.api_key, timeout=self.timeout_seconds)
            return self._client
        except ImportError as exc:
            raise GroqProviderError("Groq SDK is not installed") from exc
        except Exception as exc:
            raise GroqProviderError("Unable to initialize Groq client") from exc

    def generate(self, prompt: str) -> str:
        try:
            client = self._ensure_client()
        except GroqProviderError as exc:
            self.last_error = str(exc)
            raise

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout_seconds,
                )
                choices = getattr(response, "choices", None)
                if not choices:
                    raise GroqProviderError("Malformed Groq response: no choices")
                message = getattr(choices[0], "message", None)
                content = getattr(message, "content", None)
                if not isinstance(content, str) or not content.strip():
                    raise GroqProviderError("Malformed Groq response: empty content")
                self.last_error = None
                return content.strip()
            except GroqProviderError:
                raise
            except Exception as exc:
                last_error = exc
                name = exc.__class__.__name__.lower()
                status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
                text = str(exc).lower()

                if status in (401, 403) or "authentication" in text or "api key" in text:
                    self.last_error = "Groq authentication failure"
                    raise GroqProviderError("Groq authentication failure") from exc
                if status == 429 or "rate limit" in text:
                    if attempt < self.max_retries:
                        time.sleep(2 ** attempt)
                        continue
                    self.last_error = "Groq rate limit exceeded"
                    raise GroqProviderError("Groq rate limit exceeded") from exc

                transient = status in (408, 500, 502, 503, 504) or "timeout" in name or "network" in text or "timeout" in text
                if transient and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue

                self.last_error = "Groq network or request failure"
                raise GroqProviderError("Groq network or request failure") from exc
