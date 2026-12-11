import argparse
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.vectorstores.factory import get_vector_store
from app.chunking import parse_pdf_chunks


def copy_existing(source_backend: str):
    previous = os.getenv("VECTOR_DB")
    os.environ["VECTOR_DB"] = source_backend
    try:
        source = get_vector_store()
        records = source.get_all()
    finally:
        if previous is not None:
            os.environ["VECTOR_DB"] = previous
        else:
            os.environ.pop("VECTOR_DB", None)

    target = get_vector_store()
    if records["ids"]:
        target.upsert(
            ids=list(records["ids"]),
            embeddings=list(records["embeddings"]),
            documents=list(records["documents"]),
            metadatas=list(records["metadatas"]),
        )
    return len(records["ids"])


def reembed_directory(directory: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers is required for PDF re-embedding") from exc

    model_name = os.getenv("EMBEDDING_MODEL", "all-mpnet-base-v2")
    model = SentenceTransformer(model_name, device="cpu")
    target = get_vector_store()
    count = 0
    for pdf_path in sorted(Path(directory).rglob("*.pdf")):
        for chunk in parse_pdf_chunks(str(pdf_path)):
            payload = chunk.to_payload()
            vector = model.encode(chunk.text, normalize_embeddings=True).tolist()
            target.upsert(
                ids=[chunk.chunk_id],
                embeddings=[vector],
                documents=[chunk.text],
                metadatas=[payload],
            )
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Re-index documents into the configured local vector backend")
    parser.add_argument("--source-backend", choices=["chroma", "qdrant"], help="Copy existing embeddings from this backend")
    parser.add_argument("--pdf-directory", help="Re-embed PDF files from this directory")
    args = parser.parse_args()

    if not args.source_backend and not args.pdf_directory:
        parser.error("Specify --source-backend or --pdf-directory")

    target_backend = os.getenv("VECTOR_DB", "chroma")
    if args.source_backend:
        count = copy_existing(args.source_backend)
        print(f"Copied {count} records to {target_backend}")
    else:
        count = reembed_directory(args.pdf_directory)
        print(f"Re-indexed {count} chunks into {target_backend}")


if __name__ == "__main__":
    main()
