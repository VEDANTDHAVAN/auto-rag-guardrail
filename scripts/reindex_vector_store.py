import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

load_dotenv(os.path.join(ROOT, ".env"))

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


def reembed_directory(directory: str, embedding_model: str = None):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers is required for PDF re-embedding") from exc

    model_name = embedding_model or os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    print(f"Loading embedding model: {model_name}")
    try:
        model = SentenceTransformer(model_name, device="cpu")
    except OSError as exc:
        if "paging file" in str(exc).lower():
            raise RuntimeError(
                "Windows virtual memory is exhausted. Use the smaller cached model with "
                "--embedding-model sentence-transformers/all-MiniLM-L6-v2 and free disk space on C:."
            ) from exc
        raise

    target = get_vector_store()
    existing = target.get_all()
    existing_embeddings = existing.get("embeddings", [])
    expected_dimension = int(model.get_sentence_embedding_dimension())

    mismatch = bool(existing_embeddings) and any(
        len(embedding) != expected_dimension for embedding in existing_embeddings
    )
    if mismatch and hasattr(target, "reset_collection"):
        if hasattr(target, "_target_embedding_size"):
            target._target_embedding_size = expected_dimension
        print(
            f"Resetting vector collection: existing embedding dimension differs "
            f"from configured {expected_dimension}-dimension model"
        )
        target.reset_collection()
        existing = {"ids": []}

    existing_ids = list(existing.get("ids", []))
    if existing_ids:
        target.delete(existing_ids)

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
    parser.add_argument("--embedding-model", help="SentenceTransformer model name (default: EMBEDDING_MODEL)")
    args = parser.parse_args()

    if not args.source_backend and not args.pdf_directory:
        parser.error("Specify --source-backend or --pdf-directory")

    target_backend = os.getenv("VECTOR_DB", "chroma")
    if args.source_backend:
        count = copy_existing(args.source_backend)
        print(f"Copied {count} records to {target_backend}")
    else:
        count = reembed_directory(args.pdf_directory, args.embedding_model)
        print(f"Re-indexed {count} chunks into {target_backend}")


if __name__ == "__main__":
    main()
