import argparse
import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

from app.agents.retrieval_audit_agent import RetrievalAuditAgent
from app.evaluation import evaluate_retrieval, load_dataset


def markdown_table(rows):
    headers = ["configuration", "candidate_K", "final_N", "HitRate@K", "MRR", "Precision@K", "Recall@K", "nDCG@K", "average_context_size", "latency_seconds", "reranker_mode"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        values = []
        for header in headers:
            value = row.get(header, "")
            values.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=os.path.join(ROOT, "evaluation", "dataset.json"))
    parser.add_argument("--output-dir", default=os.path.join(ROOT, "evaluation", "experiments"))
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    rows = []

    def evaluate_config(name, candidate_k, hybrid, rerank=False, final_n=None,
                        deduplicate=True, threshold=0.0):
        agent = RetrievalAuditAgent(enable_deduplication=deduplicate)
        agent.candidate_top_k = candidate_k
        agent.final_top_n = final_n if final_n is not None else candidate_k
        agent.enable_hybrid_search = hybrid
        agent.enable_reranking = rerank
        agent.min_relevance_score = threshold

        started = time.perf_counter()
        context_sizes = []

        def retriever(query):
            result = agent.audit(query)
            context_sizes.append(len(result.retrieved_payloads))
            return result

        report = evaluate_retrieval(dataset, retriever)
        elapsed = time.perf_counter() - started
        reranker_mode = getattr(agent, "reranker_mode", "not-exposed")
        reranker_mode = getattr(getattr(agent, "reranker", None), "mode", reranker_mode)

        row = {
            "configuration": name,
            "candidate_K": candidate_k,
            "final_N": final_n if final_n is not None else candidate_k,
            "reranker_mode": reranker_mode,
            **report,
            "average_context_size": sum(context_sizes) / max(1, len(context_sizes)),
            "latency_seconds": elapsed,
        }
        rows.append(row)

    evaluate_config("dense-only-baseline-K10", 10, hybrid=False, rerank=False, final_n=10, deduplicate=False)
    for k in (5, 10, 20):
        evaluate_config(f"dense-only-K{k}", k, hybrid=False, rerank=False, final_n=k, deduplicate=False)
        evaluate_config(f"hybrid-K{k}", k, hybrid=True, rerank=False, final_n=k, deduplicate=True)

    for n in (3, 5, 8):
        evaluate_config(f"hybrid-rerank-final-N{n}", 20, hybrid=True, rerank=True, final_n=n, deduplicate=True)

    evaluate_config("hybrid-rerank-dedup", 20, hybrid=True, rerank=True, final_n=5, deduplicate=True)
    evaluate_config("hybrid-rerank-dedup-threshold", 20, hybrid=True, rerank=True, final_n=5, deduplicate=True, threshold=0.35)

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "results.csv")
    json_path = os.path.join(args.output_dir, "results.json")
    md_path = os.path.join(args.output_dir, "results.md")

    headers = ["configuration", "candidate_K", "final_N", "reranker_mode", "HitRate@K", "MRR", "Precision@K", "Recall@K", "nDCG@K", "average_context_size", "latency_seconds"]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({header: row.get(header, "") for header in headers})

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump({"dataset_size": len(dataset), "timestamp_configured": True, "results": rows}, handle, indent=2)

    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("# Retrieval Experiment Report\n\n")
        handle.write(f"Dataset size: {len(dataset)} questions.\n\n")
        handle.write(markdown_table(rows))

    print(json.dumps({"dataset_size": len(dataset)}, indent=2))


if __name__ == "__main__":
    main()
