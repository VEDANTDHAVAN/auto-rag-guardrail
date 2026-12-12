import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.evaluation import evaluate_retrieval, load_dataset


def markdown_summary(report: dict) -> str:
    lines = []
    lines.append("# Retrieval Evaluation Report")
    lines.append("")
    lines.append(f"- **Dataset size:** {report.get('dataset_size')}")
    lines.append(f"- **Macro-averaged:** {report.get('macro_averaged')}")
    lines.append(f"- **Timestamp:** {report.get('timestamp')}")
    lines.append("")
    lines.append("## Macro-averaged metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for metric in ("HitRate@K", "MRR", "Precision@K", "Recall@K", "nDCG@K"):
        value = report.get(metric, 0.0)
        lines.append(f"| {metric} | {value:.4f} |")
    lines.append("")
    lines.append("## Per-category metrics")
    lines.append("")
    categories = report.get("category_results") or {}
    if categories:
        lines.append("| Category | HitRate@K | MRR | Precision@K | Recall@K | nDCG@K |")
        lines.append("|---|---|---|---|---|---|")
        for category, values in sorted(categories.items()):
            lines.append(
                "| {cat} | {hr:.4f} | {mrr:.4f} | {p:.4f} | {r:.4f} | {n:.4f} |".format(
                    cat=category,
                    hr=values.get("HitRate@K", 0.0),
                    mrr=values.get("MRR", 0.0),
                    p=values.get("Precision@K", 0.0),
                    r=values.get("Recall@K", 0.0),
                    n=values.get("nDCG@K", 0.0),
                )
            )
    lines.append("")
    lines.append("## Per-query results")
    lines.append("")
    lines.append("| ID | Question | Category | HitRate@K | MRR | Precision@K | Recall@K | nDCG@K |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in report.get("per_query", []):
        lines.append(
            "| {qid} | {q} | {cat} | {hr:.4f} | {mrr:.4f} | {p:.4f} | {r:.4f} | {n:.4f} |".format(
                qid=row.get("id", ""),
                q=row.get("question", ""),
                cat=row.get("category", ""),
                hr=row.get("HitRate@K", 0.0),
                mrr=row.get("MRR", 0.0),
                p=row.get("Precision@K", 0.0),
                r=row.get("Recall@K", 0.0),
                n=row.get("nDCG@K", 0.0),
            )
        )
    lines.append("")
    lines.append("## Failure categories")
    lines.append("")
    failures = report.get("failure_categories") or {}
    for name, value in failures.items():
        lines.append(f"- {name}: {value}")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=os.path.join(ROOT, "evaluation", "dataset.json"))
    parser.add_argument("--output", default=os.path.join(ROOT, "evaluation", "report.json"))
    parser.add_argument("--report-md", default=None, help="Also write a Markdown summary report")
    parser.add_argument("--report-csv", default=None, help="Also write per-query results as CSV")
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)

    from app.agents.retrieval_audit_agent import RetrievalAuditAgent
    audit_agent = RetrievalAuditAgent(persist_audit=False)

    def retriever(query):
        return audit_agent.audit(query)

    report = evaluate_retrieval(dataset, retriever)
    report["timestamp"] = datetime.now(timezone.utc).isoformat()
    report["dataset_size"] = len(dataset)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    if args.report_md:
        md_dir = os.path.dirname(args.report_md)
        if md_dir:
            os.makedirs(md_dir, exist_ok=True)
        with open(args.report_md, "w", encoding="utf-8") as handle:
            handle.write(markdown_summary(report))

    if args.report_csv:
        csv_dir = os.path.dirname(args.report_csv)
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)
        with open(args.report_csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "id", "question", "category",
                    "HitRate@K", "MRR", "Precision@K", "Recall@K", "nDCG@K",
                ],
            )
            writer.writeheader()
            for row in report.get("per_query", []):
                writer.writerow(
                    {
                        "id": row.get("id", ""),
                        "question": row.get("question", ""),
                        "category": row.get("category", ""),
                        "HitRate@K": row.get("HitRate@K", 0.0),
                        "MRR": row.get("MRR", 0.0),
                        "Precision@K": row.get("Precision@K", 0.0),
                        "Recall@K": row.get("Recall@K", 0.0),
                        "nDCG@K": row.get("nDCG@K", 0.0),
                    }
                )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
