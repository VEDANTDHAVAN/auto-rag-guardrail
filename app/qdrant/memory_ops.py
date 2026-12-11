# pyright: reportUndefinedVariable=false
"""
Memory Operations for Qdrant
This module provides controlled, auditable operations for:
- Upserting vectors
- Updating payloads
- Applying time decay
- Reinforcing successful memory
- Deleting deprecated entries

All agents MUST use this layer to interact with Qdrant.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct

from app.qdrant.client import get_qdrant_client
from app.vectorstores.factory import get_vector_store


# Core Helpers
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generate_id() -> str:
    return str(uuid.uuid4())


# Upsert Operations
def upsert_memory(
    *,
    collection: str,
    vector: List[float],
    payload: Dict[str, Any],
    point_id: Optional[str] = None,
) -> str:
    """Insert or update a memory vector in Qdrant.
    Returns: point_id used for the upsert"""
    pid = point_id or _generate_id()

    enriched_payload = {
        **payload,
        "last_updated": _utc_now(),
        "created_at": payload.get("created_at", _utc_now()),
        "created_at_ts": datetime.now(timezone.utc).timestamp(),
    }

    legacy_collections = {"rag_documents", "domain_examples", "retrieval_traces", "rag_failures"}
    store = get_vector_store(collection_name=None if collection in legacy_collections else collection)
    store.upsert(
        ids=[pid],
        embeddings=[vector],
        documents=[enriched_payload.get("text") or enriched_payload.get("content_preview") or ""],
        metadatas=[enriched_payload],
    )

    return pid


# Retrieval Helpers
def retrieve_by_metadata(
    *,
    collection: str,
    filters: Dict[str, Any],
    limit: int = 10,
):
    # Retrieve points using metadata-only filtering.
    client = get_qdrant_client()

    conditions = [
        FieldCondition(
            key=key,
            match=MatchValue(value=value),
        )
        for key, value in filters.items()
    ]

    return client.scroll(
        collection_name=collection,
        limit=limit,
        scroll_filter=Filter(must=conditions),
    )[0]


# Memory Evolution
def reinforce_memory(
    *,
    collection: str,
    point_id: str,
    reinforcement_score: float,
):
    # Reinforce a memory point by increasing its weight.
    client = get_qdrant_client()

    client.set_payload(
        collection_name=collection,
        payload={
            "reinforcement_score": reinforcement_score,
            "last_reinforced": _utc_now(),
        },
        points=[point_id],
    )


def apply_time_decay(
    *,
    collection: str,
    older_than_days: int,
    decay_factor: float = 0.5,
):
    # Apply decay to memories older than a given number of days.
    client = get_qdrant_client()
    threshold = datetime.now(timezone.utc).timestamp() - (older_than_days * 86400)

    client.set_payload(
        collection_name=collection,
        payload={
            "decayed": True,
            "last_decayed": _utc_now(),
            "decay_factor": decay_factor,
        },
        filter=Filter(
            must=[
                FieldCondition(
                    key="created_at_ts",
                    range={"lt": threshold},
                )
            ]
        ),
    )


# Deletion Operations
def delete_by_metadata(
    *,
    collection: str,
    filters: Dict[str, Any],
):
    # Delete points based on metadata filters.
    legacy_collections = {"rag_documents", "domain_examples", "retrieval_traces", "rag_failures"}
    store = get_vector_store(collection_name=None if collection in legacy_collections else collection)
    all_records = store.get_all()
    ids = []
    for point_id, metadata in zip(all_records["ids"], all_records["metadatas"]):
        if all(metadata.get(key) == value for key, value in filters.items()):
            ids.append(str(point_id))
    store.delete(ids)
