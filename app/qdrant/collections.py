# pyright: reportUndefinedVariable=false
"""
Qdrant Collection Schemas for Auto-RAG Guardrail System

This module defines:
- Collection names (single source of truth)
- Vector configurations
- Collection-to-vector mappings

NOTE:
Qdrant is payload-schemaless by design.
Payload structures are documented and enforced at the application layer
via Pydantic schemas (see app/schemas/).
"""

from qdrant_client.models import Distance, VectorParams

# Collection Names
RAG_DOCUMENTS = "rag_documents"
RETRIEVAL_TRACES = "retrieval_traces"
RAG_FAILURES = "rag_failures"
SYSTEM_CONFIGS = "system_configs"
AGENT_DECISIONS = "agent_decisions"

# Vector Configurations
# Standard semantic embedding size (documents, logs, failures, decisions)
VECTOR_768 = VectorParams(size=768, distance=Distance.COSINE)

# Lighter embedding for configuration semantics
VECTOR_384 = VectorParams(size=384, distance=Distance.COSINE)

# Collection Schema Registry
COLLECTION_SCHEMAS = {
    RAG_DOCUMENTS: VECTOR_768,
    RETRIEVAL_TRACES: VECTOR_768,
    RAG_FAILURES: VECTOR_768,
    SYSTEM_CONFIGS: VECTOR_384,
    AGENT_DECISIONS: VECTOR_768,
}

# Collection Metadata (for Documentation Only)
COLLECTION_METADATA = {
    RAG_DOCUMENTS: {
        "purpose": "Stores source knowledge used by RAG (documents, code, transcripts)",
        "used_by_agents": [
            "IngestionAgent",
            "RetrievalAuditAgent",
            "RecommendationAgent",
        ],
    },
    RETRIEVAL_TRACES: {
        "purpose": "Stores retrieval behavior and quality metrics",
        "used_by_agents": [
            "RetrievalAuditAgent",
            "DriftDetectionAgent",
            "LearningAgent",
        ],
    },
    RAG_FAILURES: {
        "purpose": "Persistent memory of hallucinations and low-evidence failures",
        "used_by_agents": [
            "RetrievalAuditAgent",
            "DriftDetectionAgent",
            "LearningAgent",
        ],
    },
    SYSTEM_CONFIGS: {
        "purpose": "Embedded configuration knowledge (chunking, retrievers, prompts)",
        "used_by_agents": [
            "IngestionAgent",
            "DriftDetectionAgent",
            "RecommendationAgent",
        ],
    },
    AGENT_DECISIONS: {
        "pursose": "Evidence-backed agent decesions for auditability and explainability",
        "used_by_agents": ["AllAgents"],
    },
}


# Utility
def list_collections() -> list[str]:
    """Return all collection names."""
    return list(COLLECTION_SCHEMAS.keys())
