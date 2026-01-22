# pyright: reportUndefinedVariable=false
"""
Qdrant Initialization Script
Creates all required Qdrant collections for the Auto-RAG Guardrail System.
This script is idempotent and safe to run multiple times.

Run:
    python scripts/init_qdrant.py
"""

import os
import sys

# Add project root so "app.*" imports work
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import VectorParams

from app.qdrant.client import get_qdrant_client
from app.qdrant.collections import (
    COLLECTION_METADATA,
    COLLECTION_SCHEMAS,
)


def collection_exists(client, name: str) -> bool:
    """Check if a collection already exists."""
    collections = client.get_collections().collections
    return any(col.name == name for col in collections)


def create_collection(
    client,
    name: str,
    vector_params: VectorParams,
):
    """Create a Qdrant collection."""
    client.create_collection(
        collection_name=name,
        vectors_config=vector_params,
    )


def init_collections():
    """Initialize all required Qdrant collections."""
    client = get_qdrant_client()
    print("\nInitializing Qdrant Collections...")

    for collection_name, vector_config in COLLECTION_SCHEMAS.items():
        if collection_exists(client, collection_name):
            print(f"[✓] Collection already exists: {collection_name}")
            continue

        try:
            create_collection(client, collection_name, vector_config)
            print(f"[+] Created Collection: {collection_name}")
            # Optional: print documentation metadata
            meta = COLLECTION_METADATA.get(collection_name, {})
            if meta:
                print(f"Purpose: {meta.get('purpose')}")
                print(f"Used by Agents: {meta.get('used_by_agents')}")

        except UnexpectedResponse as exc:
            print(f"[!] Failed to create collection: {collection_name}")
            raise exc

    print("\nQdrant initialization complete.\n")


if __name__ == "__main__":
    init_collections()
