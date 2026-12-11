"""Structure-aware PDF parsing with recursive chunking and metadata."""

from typing import Dict, List

from app.chunking import parse_pdf_chunks


def parse_pdf(
    pdf_path: str,
    min_text_length: int = 40,
    chunk_size_tokens: int = 800,
    overlap_tokens: int = 120,
) -> List[Dict]:
    """Return recursive chunks with page, heading, source, and chunk metadata."""
    chunks = parse_pdf_chunks(
        pdf_path,
        chunk_size_tokens=chunk_size_tokens,
        overlap_tokens=overlap_tokens,
        min_text_length=min_text_length,
    )
    return [
        {
            "text": chunk.text,
            "page": chunk.page,
            "block_index": chunk_index,
            "section_heading": chunk.section_heading,
            "chunk_id": chunk.chunk_id,
            "source_file": chunk.source_file,
        }
        for chunk_index, chunk in enumerate(chunks)
    ]
