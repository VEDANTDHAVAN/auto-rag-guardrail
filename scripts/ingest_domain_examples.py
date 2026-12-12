# pyright: reportUndefinedVariable=false
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from sentence_transformers import SentenceTransformer

from app.qdrant.client import get_qdrant_client
from app.qdrant.collections import DOMAIN_EXAMPLES
from app.qdrant.memory_ops import upsert_memory


def main():
    print("Loading domain seed data...")
    path = os.path.join(ROOT, "data/domain_seed_data.json")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Seed file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        domain_data = json.load(f)

    client = get_qdrant_client()
    model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))

    print("Ingesting into DOMAIN_EXAMPLES...")

    for domain, examples in domain_data.items():
        for example in examples:
            vector = model.encode(example, normalize_embeddings=True).tolist()

            upsert_memory(
                collection=DOMAIN_EXAMPLES,
                vector=vector,
                payload={
                    "domain": domain,
                    "seed_text": example,
                },
            )
            print(f"[✓] Added seed: {domain} -> {example[:50]}...")

    print("\nCompleted domain seed ingestion.\n")


if __name__ == "__main__":
    main()
