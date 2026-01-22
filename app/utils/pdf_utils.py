"""
PDF Utilities

Responsibilities:
- Extract readable text blocks from PDFs
- Preserve page-level traceability
- Provide clean chunks for ingestion or domain classification

This module intentionally avoids complex layout heuristics
to ensure deterministic and explainable behavior.
"""

from typing import Dict, List

from pypdf import PdfReader


def extract_pdf_blocks(
    pdf_path: str,
    min_block_length: int = 50,
    max_block_length: int = 500,
) -> List[Dict]:
    """
    Extract text blocks from a PDF with page-level metadata.

    Returns:
        List of dicts:
        {
            "text": str,
            "page": int
        }
    """

    reader = PdfReader(pdf_path)
    blocks: List[Dict] = []

    for page_index, page in enumerate(reader.pages):
        raw_text = page.extract_text()

        if not raw_text:
            continue

        # Normalize whitespace
        raw_text = raw_text.replace("\n", " ").strip()

        # Split into sentence-like chunks
        sentences = raw_text.split(". ")

        current_block = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(current_block) + len(sentence) < max_block_length:
                current_block += sentence + ". "
            else:
                if len(current_block) >= min_block_length:
                    blocks.append(
                        {
                            "text": current_block.strip(),
                            "page": page_index + 1,
                        }
                    )
                current_block = sentence + ". "

        # Flush remaining block
        if len(current_block) >= min_block_length:
            blocks.append(
                {
                    "text": current_block.strip(),
                    "page": page_index + 1,
                }
            )

    return blocks
