"""Phase 4: controlled retrieval experiments over the 33-question dataset.

Reuses a single RetrievalAuditAgent (embedding model loaded once) and toggles
retrieval parameters between configurations. Because the labeled chunk IDs are
path-dependent, metrics match retrieved evidence by `source_file` against
`expected_sources` (genuine, non-mock, source-level measurement).

Configurations:
  - Dense-only, candidate K = 5 / 10 / 20
  - Hybrid search, candidate K = 5 / 10 / 20
  - Hybrid + reranking, final N = 3 / 5 / 8 (candidate K = 20)
  - Hybrid + reranking + deduplication (K = 20, N = 5)
  - Hybrid + reranking + deduplication + relevance threshold (K = 20, N = 5, thr = 0.35)

Metrics are evaluated at the dataset cutoff k = 10 (each row's `k`).
"""
import json
import math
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
    collection = client.create_collection(name="documents", metadata={"hnsw:space": "cosine"})
    model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"), device="cpu")
    ids, embeddings, documents, metadatas = [], [], [], []
    for name in sorted(os.listdir(pdf_dir)):
        if not name.lower().endswith(".pdf"):
            continue
        for chunk in parse_pdf_chunks(os.path.join(pdf_dir, name)):
            ids.append(chunk.chunk_id)
            embeddings.append(model.encode(chunk.text, normalize_embeddings=True).tolist())
            documents.append(chunk.text)
            metadatas.append(chunk.to_payload())
    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    class Store:
        def __init__(self, c):
            self.c = c
        def search(self, query_embedding, top_k=10, where=None):
            res = self.c.query(query_embeddings=[query_embedding], n_results=top_k, where=where,
                               include=["documents", "metadatas", "distances"])
            out = []
            for i in range(len(res.get("ids", [[]])[0])):
                meta = res.get("metadatas", [[]])[0][i] or {}
                dist = res.get("distances", [[]])[0][i]
                out.append({
                    "id": str(res["ids"][0][i]),
                    "text": res.get("documents", [[]])[0][i] or "",
                    "metadata": meta,
                    "score": max(0.0, 1.0 - float(dist)),
                    "source": meta.get("source_file") or meta.get("source") or "unknown",
                })
            return out
        def get_all(self):
            res = self.c.get(include=["documents", "metadatas", "embeddings"])
            return {"ids": list(res.get("ids", [])), "embeddings": list(res.get("embeddings", [])),
                    "documents": list(res.get("documents", [])), "metadatas": list(res.get("metadatas", []))}
        def count(self):
            return self.c.count()

    return Store(collection)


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
    return len(set(relevant).intersection(retrieved[:k])) / k


def recall(relevant, retrieved):
    s = set(relevant)
    if not s:
        return 0.0
    return len(s.intersection(retrieved)) / len(s)


def ndcg(relevant, retrieved, k):
    sset = set(relevant)
    dcg = 0.0
    seen = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in sset and item not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(item)
    ideal = min(len(sset), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal + 1))
    return dcg / idcg if idcg else 0.0


def run_config(agent, dataset, candidate_k, final_n, hybrid, rerank, dedup, threshold):
    agent.candidate_top_k = candidate_k
    agent.final_top_n = final_n
    agent.enable_hybrid_search = hybrid
    agent.enable_reranking = rerank
    agent.enable_deduplication = dedup
    agent.min_relevance_score = threshold

    totals = {"HitRate@K": 0.0, "MRR": 0.0, "Precision@K": 0.0, "Recall@K": 0.0, "nDCG@K": 0.0}
    context_sizes = []
    t0 = time.perf_counter()
    for row in dataset:
        result = agent.audit(row["question"])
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
        totals["HitRate@K"] += hit_rate(relevant, retrieved, k)
        totals["MRR"] += mrr_score(relevant, retrieved)
        totals["Precision@K"] += precision(relevant, retrieved, k)
        totals["Recall@K"] += recall(relevant, retrieved)
        totals["nDCG@K"] += ndcg(relevant, retrieved, k)
    elapsed = time.perf_counter() - t0
    n = max(1, len(dataset))
    return {
        "candidate_K": candidate_k,
        "final_N": final_n,
        "latency_seconds": round(elapsed, 2),
        "average_context_size": round(sum(context_sizes) / max(1, len(context_sizes)), 2),
        **{m: round(totals[m] / n, 4) for m in totals},
    }


def main():
    dataset_path = os.path.join(ROOT, "evaluation", "dataset.json")
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    store = build_ephemeral_store(os.path.join(ROOT, "assets"))
    raa.get_vector_store = lambda collection_name=None: store
    agent = RetrievalAuditAgent(persist_audit=False)

    configs = [
        # name, candidate_k, final_n, hybrid, rerank, dedup, threshold
        ("dense-only-K5", 5, 5, False, False, False, 0.0),
        ("dense-only-K10", 10, 10, False, False, False, 0.0),
        ("dense-only-K20", 20, 20, False, False, False, 0.0),
        ("hybrid-K5", 5, 5, True, False, False, 0.0),
        ("hybrid-K10", 10, 10, True, False, False, 0.0),
        ("hybrid-K20", 20, 20, True, False, False, 0.0),
        ("hybrid-rerank-N3", 20, 3, True, True, True, 0.0),
        ("hybrid-rerank-N5", 20, 5, True, True, True, 0.0),
        ("hybrid-rerank-N8", 20, 8, True, True, True, 0.0),
        ("hybrid-rerank-dedup-threshold", 20, 5, True, True, True, 0.35),
    ]

    rows = []
    for name, ck, fn, hyb, rr, ded, thr in configs:
        row = {"configuration": name}
        row.update(run_config(agent, dataset, ck, fn, hyb, rr, ded, thr))
        rows.append(row)
        print(f"{name:32} HitRate={row['HitRate@K']:.3f} MRR={row['MRR']:.3f} "
              f"Precision={row['Precision@K']:.3f} Recall={row['Recall@K']:.3f} "
              f"nDCG={row['nDCG@K']:.3f} ctx={row['average_context_size']} "
              f"lat={row['latency_seconds']}s")

    out_dir = os.path.join(ROOT, "evaluation", "experiments")
    os.makedirs(out_dir, exist_ok=True)

    # CSV
    import csv
    csv_path = os.path.join(out_dir, "results.csv")
    headers = ["configuration", "candidate_K", "final_N", "HitRate@K", "MRR", "Precision@K",
               "Recall@K", "nDCG@K", "average_context_size", "latency_seconds"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for row in rows:
            w.writerow({h: row.get(h, "") for h in headers})

    # Markdown
    md_path = os.path.join(out_dir, "results.md")
    lines = ["# Phase 4 Retrieval Experiments", "",
             f"Dataset size: {len(dataset)} questions (33). Metrics at dataset cutoff k=10.",
             "Evidence matched by source_file (labeled chunk IDs are path-dependent and not reproducible here).",
             "", "| Configuration | K | N | HitRate@K | MRR | Precision@K | Recall@K | nDCG@K | Avg ctx | Latency |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append("| {cfg} | {k} | {n} | {hr:.3f} | {mrr:.3f} | {p:.3f} | {r:.3f} | {nd:.3f} | {ctx} | {lat}s |".format(
            cfg=row["configuration"], k=row["candidate_K"], n=row["final_N"],
            hr=row["HitRate@K"], mrr=row["MRR"], p=row["Precision@K"], r=row["Recall@K"],
            nd=row["nDCG@K"], ctx=row["average_context_size"], lat=row["latency_seconds"]))
    lines.append("")
    lines.append("## Notes")
    lines.append("- Reranking falls back to original ranking when the cross-encoder is unavailable (offline env).")
    lines.append("- Chunk-level labels are path-dependent; this run uses source-level matching against expected_sources.")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # JSON
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset_size": len(dataset), "results": rows}, f, indent=2)

    print("\nWrote", csv_path, md_path)


if __name__ == "__main__":
    main()
