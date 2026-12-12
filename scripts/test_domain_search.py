import os
import sys

from sentence_transformers import SentenceTransformer

from app.qdrant.client import get_qdrant_client
from app.qdrant.collections import DOMAIN_EXAMPLES


def main():
    client = get_qdrant_client()
    model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))

    query = "Is the Covid vaccine harmful?"
    vector = model.encode(query, normalize_embeddings=True).tolist()

    print("Testing vector search...")

    response = client.query_points(
        collection_name=DOMAIN_EXAMPLES,
        query=vector,
        limit=5,
        with_payload=True,
    )

    for p in response.points:
        print(
            {
                "score": p.score,
                "domain": p.payload.get("domain"),
                "seed_text": p.payload.get("seed_text"),
            }
        )


if __name__ == "__main__":
    main()
