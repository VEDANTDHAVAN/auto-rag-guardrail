# pyright: reportUndefinedVariable=false
"""
Qdrant Client Wrapper

This module provides a single, reusable Qdrant client instance
for the entire Auto-RAG Guardrail System.

Responsibilities:
- Establish connection to Qdrant
- Centralize configuration
- Provide health checks

NOTE:
Collection creation and memory operations are handled elsewhere.
"""

import os

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse


class QdrantClientManager:
    _client: QdrantClient | None = None

    @classmethod
    def get_client(cls) -> QdrantClient:
        # Return a shared Qdrant client instance.
        # Create one if it doesn't exist.
        if cls._client is None:
            cls._client = cls._create_client()
        return cls._client

    @staticmethod
    def _create_client() -> QdrantClient:
        # Create a new Qdrant client using environment configurations.
        host = os.getenv("QDRANT_HOST", "localhost")
        port = int(os.getenv("QDRANT_PORT", "6333"))

        try:
            client = QdrantClient(host=host, port=port, timeout=30)
            client.get_collections()  # simple health check
            return client

        except UnexpectedResponse as exc:
            raise RuntimeError(f"Failed to connect to qdrant at {host}:{port}") from exc


def get_qdrant_client() -> QdrantClient:
    # Convenience function for dependency injection.
    return QdrantClientManager.get_client()
