"""
One-shot ingestion test for Qdrant Cloud.

This script:
    - Uses IngestionAgent
    - Writes a single vector into rag_documents
    - Prints the created point ID
"""

from app.agents.ingestion_agent import IngestionAgent, IngestionItem
from app.qdrant.client import get_qdrant_client
from app.qdrant.collections import RAG_DOCUMENTS


def main():
    agent = IngestionAgent()
    item = IngestionItem(
        content="RAG Systems may hallucinate when retrieval confidence is low.",
        metadata={
            "source_type": "doc",
            "language": "en",
            "domain": "ai_safety",
            "test_run": True,
        },
    )

    point_ids = agent.ingest([item])
    print("\nIngestion Successful.")
    print("Created point ID:", point_ids[0])

    # Optional verification: count points
    client = get_qdrant_client()
    points, _ = client.scroll(
        collection_name=RAG_DOCUMENTS,
        limit=10,
    )
    print(f"Total points found in '{RAG_DOCUMENTS}': {len(points)}")


if __name__ == "__main__":
    main()
