import argparse
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.evaluation import evaluate_retrieval, load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=os.path.join(ROOT, "evaluation", "dataset.json"))
    parser.add_argument("--output", default=os.path.join(ROOT, "evaluation", "report.json"))
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)

    def retriever(query):
        # Deterministic offline fallback; replace by plugging a live RetrievalAuditAgent retriever.
        return [{"payload":{"source_file":"rag_halucination.pdf","text":"retrieval confidence"}},
                {"payload":{"source_file":"qdrant.pdf","text":"vector database"}}]

    report = evaluate_retrieval(dataset, retriever)
    report["timestamp"] = datetime.now(timezone.utc).isoformat()
    report["dataset_size"] = len(dataset)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
