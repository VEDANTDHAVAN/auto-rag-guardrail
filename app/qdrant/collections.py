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

try:
    from qdrant_client.models import Distance, VectorParams
except ImportError:
    Distance = None
    VectorParams = None

# Collection Names
RAG_DOCUMENTS = "rag_documents"
RETRIEVAL_TRACES = "retrieval_traces"
RAG_FAILURES = "rag_failures"
SYSTEM_CONFIGS = "system_configs"
AGENT_DECISIONS = "agent_decisions"
DOMAIN_EXAMPLES = "domain_examples"
MISINFORMATION_INCIDENTS = "misinformation_incidents"

# Vector Configurations
# Standard semantic embedding size (documents, logs, failures, decisions)
VECTOR_768 = VectorParams(size=768, distance=Distance.COSINE) if VectorParams else None
VECTOR_384 = VectorParams(size=384, distance=Distance.COSINE) if VectorParams else None

# Default application embedding is MiniLM (384 dimensions). Keep the legacy
# 768 constants for optional MPNet deployments; active collections below use 384.

MISINFO_KB = "misinformation_kb"
# Collection Schema Registry
COLLECTION_SCHEMAS = {
    RAG_DOCUMENTS: VECTOR_384,
    RETRIEVAL_TRACES: VECTOR_384,
    RAG_FAILURES: VECTOR_384,
    SYSTEM_CONFIGS: VECTOR_384,
    AGENT_DECISIONS: VECTOR_384,
    DOMAIN_EXAMPLES: VECTOR_384,          # Embedding-based domain classifier
    MISINFORMATION_INCIDENTS: VECTOR_384, # Logging + analytics
    MISINFO_KB: VECTOR_384,  # supports text, image, audio after projection
}

# Collection Metadata (for Documentation Only)
COLLECTION_METADATA = {
    RAG_DOCUMENTS: {
        "purpose": "Stores multimodal knowledge (text, images, audio, PDFs) used for RAG",
        "used_by_agents": [
            "IngestionAgent",
            "RetrievalAuditAgent",
            "DomainClassifier",
            "GuardrailDecisionAgent",
        ],
    },
    RETRIEVAL_TRACES: {
        "purpose": "Stores retrieval behavior and confidence logs for audits",
        "used_by_agents": ["RetrievalAuditAgent", "LearningAgent"],
    },
    RAG_FAILURES: {
        "purpose": "Stores confirmed low-evidence or hallucination cases",
        "used_by_agents": ["GuardrailDecisionAgent", "LearningAgent"],
    },
    SYSTEM_CONFIGS: {
        "purpose": "Embedded configuration knowledge (chunking, thresholds, retriever settings)",
        "used_by_agents": ["AllAgents"],
    },
    AGENT_DECISIONS: {
        "purpose": "Evidence-backed safety decisions for explainability and trust",
        "used_by_agents": ["AllAgents"],
    },
    DOMAIN_EXAMPLES: {
        "purpose": "Seed vectors for embedding-based multi-domain classification",
        "used_by_agents": ["DomainClassifier"],
    },
    MISINFORMATION_INCIDENTS: {
        "purpose": "Logs of blocked/flagged misinformation cases for analytics",
        "used_by_agents": ["GuardrailDecisionAgent", "MonitoringDashboard"],
    },
    MISINFO_KB: {
    "purpose": "Stores multimodal misinformation examples for embedding-based detection",
    "used_by_agents": ["MisinfoIngestionAgent", "MisinformationClassifier"],
    },
}
# Utility
def list_collections() -> list[str]:
    """Return all collection names."""
    return list(COLLECTION_SCHEMAS.keys())
