import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from sentence_transformers import SentenceTransformer

from app.qdrant.client import get_qdrant_client
from app.qdrant.collections import DOMAIN_EXAMPLES


def main():
    client = get_qdrant_client()
    model = SentenceTransformer("all-mpnet-base-v2")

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
