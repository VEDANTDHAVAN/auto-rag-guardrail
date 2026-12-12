import os
from dataclasses import dataclass
from typing import List


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer")


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number")


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized not in {"true", "false", "1", "0", "yes", "no"}:
        raise ValueError(f"{name} must be true or false")
    return normalized in {"true", "1", "yes"}


@dataclass(frozen=True)
class AppConfig:
    chunk_size_tokens: int = 800
    chunk_overlap_tokens: int = 120
    retrieval_depth: int = 10
    retrieval_top_k: int = 20
    rerank_top_n: int = 5
    min_relevance_score: float = 0.0
    enable_hybrid_search: bool = True
    hybrid_bm25_weight: float = 0.35
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranking: bool = True
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "simple"
    llm_fallback_to_simple: bool = True
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = 0.1
    groq_max_tokens: int = 512
    groq_timeout_seconds: float = 30.0
    groq_max_retries: int = 2
    entity_extractor: str = "heuristic"
    vector_db: str = "chroma"
    chroma_path: str = "./data/chroma"
    qdrant_path: str = "./data/qdrant"
    qdrant_collection: str = "documents"
    chroma_collection: str = "documents"


def load_config() -> tuple[AppConfig, List[str]]:
    errors: List[str] = []
    try:
        chunk_size = env_int("CHUNK_SIZE_TOKENS", 800)
        chunk_overlap = env_int("CHUNK_OVERLAP_TOKENS", 120)
        retrieval_depth = env_int("RETRIEVAL_DEPTH", 10)
        retrieval_top_k = env_int("RETRIEVAL_TOP_K", 20)
        rerank_top_n = env_int("RERANK_TOP_N", 5)
        min_relevance_score = env_float("MIN_RELEVANCE_SCORE", 0.0)
        bm25_weight = env_float("HYBRID_BM25_WEIGHT", 0.35)
        enable_hybrid_search = env_bool("ENABLE_HYBRID_SEARCH", True)
        enable_reranking = env_bool("ENABLE_RERANKING", True)
        fallback = env_bool("LLM_FALLBACK_TO_SIMPLE", True)
        temperature = env_float("GROQ_TEMPERATURE", 0.1)
        max_tokens = env_int("GROQ_MAX_TOKENS", 512)
        timeout = env_float("GROQ_TIMEOUT_SECONDS", 30.0)
        retries = env_int("GROQ_MAX_RETRIES", 2)

        if chunk_size <= 0:
            errors.append("CHUNK_SIZE_TOKENS must be positive")
        if chunk_overlap < 0:
            errors.append("CHUNK_OVERLAP_TOKENS cannot be negative")
        if chunk_overlap >= chunk_size:
            errors.append("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        if retrieval_depth <= 0:
            errors.append("RETRIEVAL_DEPTH must be positive")
        if retrieval_top_k <= 0:
            errors.append("RETRIEVAL_TOP_K must be positive")
        if rerank_top_n <= 0:
            errors.append("RERANK_TOP_N must be positive")
        if not 0.0 <= min_relevance_score <= 1.0:
            errors.append("MIN_RELEVANCE_SCORE must be between 0 and 1")
        if not 0.0 <= bm25_weight <= 1.0:
            errors.append("HYBRID_BM25_WEIGHT must be between 0 and 1")
        if not 0.0 <= temperature <= 2.0:
            errors.append("GROQ_TEMPERATURE must be between 0 and 2")
        if max_tokens <= 0:
            errors.append("GROQ_MAX_TOKENS must be positive")
        if timeout <= 0:
            errors.append("GROQ_TIMEOUT_SECONDS must be positive")
        if retries < 0:
            errors.append("GROQ_MAX_RETRIES cannot be negative")

        provider = os.getenv("LLM_PROVIDER", "simple").strip().lower()
        if provider not in {"simple", "groq"}:
            errors.append("LLM_PROVIDER must be 'simple' or 'groq'")
        if provider == "groq" and not os.getenv("GROQ_API_KEY", "").strip() and not fallback:
            errors.append("GROQ_API_KEY is required when LLM_PROVIDER=groq and fallback is disabled")

        entity_extractor = os.getenv("ENTITY_EXTRACTOR", "heuristic").strip().lower()
        vector_db = os.getenv("VECTOR_DB", "chroma").strip().lower()
        if vector_db not in {"chroma", "qdrant"}:
            errors.append("Unsupported VECTOR_DB: " + vector_db)

        chroma_path = os.getenv("CHROMA_PATH", "./data/chroma").strip()
        qdrant_path = os.getenv("QDRANT_PATH", "./data/qdrant").strip()
        if not chroma_path:
            errors.append("CHROMA_PATH cannot be empty")
        if not qdrant_path:
            errors.append("QDRANT_PATH cannot be empty")

        active_path = chroma_path if vector_db == "chroma" else qdrant_path
        if vector_db == "qdrant" and os.getenv("QDRANT_URL", "").strip():
            pass
        elif active_path:
            try:
                from pathlib import Path
                directory = Path(active_path)
                directory.mkdir(parents=True, exist_ok=True)
                probe = directory / ".config-write-test"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
            except Exception as exc:
                errors.append(f"Vector storage path is not writable: {active_path} ({exc.__class__.__name__})")

        if entity_extractor not in {"heuristic", "llm", "llm_then_heuristic"}:
            errors.append("ENTITY_EXTRACTOR must be heuristic, llm, or llm_then_heuristic")

        config = AppConfig(
            chunk_size_tokens=chunk_size,
            chunk_overlap_tokens=chunk_overlap,
            retrieval_depth=retrieval_depth,
            retrieval_top_k=retrieval_top_k,
            rerank_top_n=rerank_top_n,
            min_relevance_score=min_relevance_score,
            enable_hybrid_search=enable_hybrid_search,
            hybrid_bm25_weight=bm25_weight,
            reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            enable_reranking=enable_reranking,
            embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            llm_provider=provider,
            llm_fallback_to_simple=fallback,
            groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            groq_temperature=temperature,
            groq_max_tokens=max_tokens,
            groq_timeout_seconds=timeout,
            groq_max_retries=retries,
            entity_extractor=entity_extractor,
            vector_db=vector_db,
            chroma_path=chroma_path,
            qdrant_path=qdrant_path,
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "documents"),
            chroma_collection=os.getenv("CHROMA_COLLECTION", "documents"),
        )
        return config, errors
    except ValueError as exc:
        return AppConfig(), [str(exc)]


# Backward-compatible module constants used by existing code
_config, _CONFIG_ERRORS = load_config()
CHUNK_SIZE_TOKENS = _config.chunk_size_tokens
CHUNK_OVERLAP_TOKENS = _config.chunk_overlap_tokens
RETRIEVAL_DEPTH = _config.retrieval_depth
RETRIEVAL_TOP_K = _config.retrieval_top_k
RERANK_TOP_N = _config.rerank_top_n
MIN_RELEVANCE_SCORE = _config.min_relevance_score
ENABLE_HYBRID_SEARCH = _config.enable_hybrid_search
HYBRID_BM25_WEIGHT = _config.hybrid_bm25_weight
RERANKER_MODEL = _config.reranker_model
ENABLE_RERANKING = _config.enable_reranking
EMBEDDING_MODEL = _config.embedding_model
