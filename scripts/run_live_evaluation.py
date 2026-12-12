"""Real end-to-end retrieval evaluation (ephemeral vector store, real embeddings).

Parses the two corpus PDFs, embeds every chunk with the configured SentenceTransformer,
stores them in an in-memory (ephemeral) Chroma instance, injects it into the real
RetrievalAuditAgent (monkeypatching the vector-store factory so no legacy persistent
client is created), and runs the agent over the 33-question dataset.

Because the dataset's `relevant_chunk_ids` are path-dependent hashes generated at a
different ingestion path, they cannot be reproduced here. This run therefore matches
retrieved evidence by `source_file` against `expected_sources` — a genuine, non-mock
retrieval measurement, labeled source-level.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["VECTOR_DB"] = "chroma"

import chromadb  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from app.chunking import parse_pdf_chunks  # noqa: E402
from app.config import load_config  # noqa: E402
import app.agents.retrieval_audit_agent as raa  # noqa: E402
from app.agents.retrieval_audit_agent import RetrievalAuditAgent  # noqa: E402


def build_ephemeral_store(pdf_dir):
    client = chromadb.Client()
    collection = client.create_collection(
        name="documents", metadata={"hnsw:space": "cosine"}
    )
    model = SentenceTransformer(
        os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        device="cpu",
    )

    ids, embeddings, documents, metadatas = [], [], [], []
    for name in sorted(os.listdir(pdf_dir)):
        if not name.lower().endswith(".pdf"):
            continue
        pdf_path = os.path.join(pdf_dir, name)
        for chunk in parse_pdf_chunks(pdf_path):
            vec = model.encode(chunk.text, normalize_embeddings=True).tolist()
            ids.append(chunk.chunk_id)
            embeddings.append(vec)
            documents.append(chunk.text)
            metadatas.append(chunk.to_payload())
    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    class EphemeralStore:
        def __init__(self, collection):
            self.collection = collection
            self.backend = "chroma"

        def search(self, query_embedding, top_k=10, where=None):
            res = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            out = []
            for i in range(len(res.get("ids", [[]])[0])):
                pid = res["ids"][0][i]
                doc = res.get("documents", [[]])[0][i] or ""
                meta = res.get("metadatas", [[]])[0][i] or {}
                dist = res.get("distances", [[]])[0][i]
                out.append({
                    "id": str(pid),
                    "text": doc,
                    "metadata": meta,
                    "score": max(0.0, 1.0 - float(dist)),
                    "source": meta.get("source_file") or meta.get("source") or "unknown",
                })
            return out

        def get_all(self):
            res = self.collection.get(include=["documents", "metadatas", "embeddings"])
            return {
                "ids": list(res.get("ids", [])),
                "embeddings": list(res.get("embeddings", [])),
                "documents": list(res.get("documents", [])),
                "metadatas": list(res.get("metadatas", [])),
            }

        def count(self):
            return self.collection.count()

    return EphemeralStore(collection)


def hit_rate(relevant, retrieved, k):
    s = set(relevant)
    return 1.0 if s.intersection(retrieved[:k]) else 0.0


def mrr_score(relevant, retrieved):
    s = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in s:
            return 1.0 / rank
    return 0.0


def precision(relevant, retrieved, k):
    if k <= 0:
        return 0.0
    s = set(relevant)
    return len(s.intersection(retrieved[:k])) / k


def recall(relevant, retrieved):
    s = set(relevant)
    if not s:
        return 0.0
    return len(s.intersection(retrieved)) / len(s)


def ndcg(relevant, retrieved, k):
    import math
    s = list(dict.fromkeys(relevant))  # unique, order-preserving
    sset = set(s)
    dcg = 0.0
    seen = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in sset and item not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(item)
    ideal = min(len(sset), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal + 1))
    return dcg / idcg if idcg else 0.0


def main():
    dataset_path = os.path.join(ROOT, "evaluation", "dataset.json")
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    store = build_ephemeral_store(os.path.join(ROOT, "assets"))

    # Inject the ephemeral store so the agent never touches the legacy persistent dir.
    # The agent module binds get_vector_store at import time, so patch that name.
    raa.get_vector_store = lambda collection_name=None: store

    agent = RetrievalAuditAgent(persist_audit=False)

    print(f"Store chunks: {store.count()}; dataset questions: {len(dataset)}")

    METRICS = ("HitRate@K", "MRR", "Precision@K", "Recall@K", "nDCG@K")
    totals = {m: 0.0 for m in METRICS}
    per_query = []
    cats = {}
    context_sizes = []
    t0 = time.perf_counter()

    for row in dataset:
        q = row["question"]
        result = agent.audit(q)
        context_sizes.append(len(result.retrieved_payloads))
        retrieved = []
        for item in result.retrieved_payloads:
            payload = item.get("payload", {})
            source = payload.get("source_file") or payload.get("source") or ""
            chunk_id = payload.get("chunk_id")
            key = os.path.basename(str(source)) if str(source) else str(chunk_id)
            retrieved.append(key)

        relevant = list(row.get("expected_sources") or [])
        k = int(row.get("k", 10))
        m = {
            "HitRate@K": hit_rate(relevant, retrieved, k),
            "MRR": mrr_score(relevant, retrieved),
            "Precision@K": precision(relevant, retrieved, k),
            "Recall@K": recall(relevant, retrieved),
            "nDCG@K": ndcg(relevant, retrieved, k),
        }
        for name in METRICS:
            totals[name] += m[name]
        cat = row.get("category", "uncategorized")
        bucket = cats.setdefault(cat, {"n": 0, **{name: 0.0 for name in METRICS}})
        bucket["n"] += 1
        for name in METRICS:
            bucket[name] += m[name]
        per_query.append({"id": row.get("id"), "question": q, "category": cat, **m})

    elapsed = time.perf_counter() - t0
    n = max(1, len(dataset))
    macro = {m: totals[m] / n for m in METRICS}
    category_results = {
        c: {name: v[name] / v["n"] for name in METRICS} for c, v in cats.items()
    }

    report = {
        "method": "live ephemeral chroma + real embeddings (source-level matching)",
        "dataset_size": n,
        "store_chunks": store.count(),
        "latency_seconds": elapsed,
        "average_context_size": sum(context_sizes) / max(1, len(context_sizes)),
        "macro_averaged": True,
        **macro,
        "category_results": category_results,
        "per_query": per_query,
    }

    out_dir = os.path.join(ROOT, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "live_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== LIVE END-TO-END (source-level matching) ===")
    for m in METRICS:
        print(f"{m}: {macro[m]:.4f}")
    print(f"avg context size: {report['average_context_size']:.2f}")
    print(f"latency: {elapsed:.2f}s")
    print("\nPer-category:")
    for c, v in sorted(category_results.items()):
        print(f"  {c}: " + ", ".join(f"{m}={v[m]:.3f}" for m in METRICS))


if __name__ == "__main__":
    main()
