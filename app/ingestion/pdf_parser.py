"""
Layout-aware PDF parser using PyMuPDF.
Extracts text blocks with page-level metadata.
"""

from typing import Dict, List

import fitz  # PyMuPDF


def parse_pdf(
    pdf_path: str,
    min_text_length: int = 40,
) -> List[Dict]:
    """
    Parse a PDF into layout-aware text blocks.

    Returns a list of dicts:
        {
         "text": str,
         "page": int,
         "block_index": int,
        }
    """
    doc = fitz.open(pdf_path)
    blocks = []

    for page_index, page in enumerate(doc):
        page_blocks = page.get_text("blocks")

        for block_index, block in enumerate(page_blocks):
            text = block[4].strip()

            if len(text) < min_text_length:
                continue

            blocks.append(
                {
                    "text": text,
                    "page": page_index + 1,
                    "block_index": block_index,
                }
            )

        return blocks
