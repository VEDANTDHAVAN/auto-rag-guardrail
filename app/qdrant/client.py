# pyright: reportUndefinedVariable=false
"""
Qdrant Client Wrapper

Provides a single, reusable Qdrant client instance for the entire
Auto-RAG Guardrail System.

Supports:
- Local Qdrant (Docker / self-hosted)
- Qdrant Cloud (URL + API key)

Responsibilities:
- Establish connection to Qdrant
- Centralize configuration
- Provide health checks
"""

import os
from typing import Optional

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

load_dotenv()


class QdrantClientManager:
    _client: Optional[QdrantClient] = None

    @classmethod
    def get_client(cls) -> QdrantClient:
        # Return a shared Qdrant client instance.
        # Create one if it doesn't exist.
        if cls._client is None:
            cls._client = cls._create_client()
        return cls._client

    @staticmethod
    def _create_client() -> QdrantClient:
        # Create a new Qdrant client using either:
        # - Qdrant Cloud (URL + API key), or
        # - Local Qdrant (host + port)
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")

        try:
            if qdrant_url:
                client = QdrantClient(
                    url=qdrant_url,
                    api_key=qdrant_api_key,
                    timeout=30,
                )
            else:
                # ---------- Local configuration ----------
                host = os.getenv("QDRANT_HOST", "localhost")
                port = int(os.getenv("QDRANT_PORT", "6333"))

                client = QdrantClient(
                    host=host,
                    port=port,
                    timeout=30,
                )

            # Health check (fails fast if misconfigured)
            client.get_collections()
            return client

        except UnexpectedResponse as exc:
            raise RuntimeError(
                "Failed to connect to Qdrant. "
                "Check QDRANT_URL / QDRANT_API_KEY or QDRANT_HOST / QDRANT_PORT."
            ) from exc


def get_qdrant_client() -> QdrantClient:
    # Convenience function for dependency injection.
    return QdrantClientManager.get_client()
