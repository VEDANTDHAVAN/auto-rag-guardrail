import os

from app.llms.simple_llm import SimpleLLM


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized not in {"true", "false", "1", "0", "yes", "no"}:
        raise ValueError(f"{name} must be true or false")
    return normalized in {"true", "1", "yes"}


def create_llm():
    provider = os.getenv("LLM_PROVIDER", "simple").strip().lower()
    fallback_enabled = env_bool("LLM_FALLBACK_TO_SIMPLE", True)

    if provider in {"", "simple"}:
        return SimpleLLM(), "simple", None

    if provider != "groq":
        raise ValueError("LLM_PROVIDER must be 'simple' or 'groq'")

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    if not api_key:
        if fallback_enabled:
            return SimpleLLM(), "simple", "GROQ_API_KEY is missing; using SimpleLLM fallback"
        raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq")

    try:
        temperature = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
        max_tokens = int(os.getenv("GROQ_MAX_TOKENS", "512"))
        timeout = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30"))
        retries = int(os.getenv("GROQ_MAX_RETRIES", "2"))
    except ValueError as exc:
        raise ValueError("Invalid Groq numeric configuration") from exc

    if not 0.0 <= temperature <= 2.0:
        raise ValueError("GROQ_TEMPERATURE must be between 0 and 2")
    if max_tokens <= 0:
        raise ValueError("GROQ_MAX_TOKENS must be positive")
    if timeout <= 0:
        raise ValueError("GROQ_TIMEOUT_SECONDS must be positive")
    if retries < 0:
        raise ValueError("GROQ_MAX_RETRIES cannot be negative")

    from app.llms.groq_provider import GroqProvider
    return GroqProvider(
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout,
        max_retries=retries,
    ), "groq", None
