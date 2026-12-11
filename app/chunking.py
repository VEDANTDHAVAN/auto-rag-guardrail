import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, List, Dict, Any

import fitz

from app.config import CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS


@dataclass
class Chunk:
    text: str
    source_file: str
    page: int
    section_heading: str
    chunk_id: str

    def to_payload(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "content_preview": self.text,
            "source_file": self.source_file,
            "page": self.page,
            "section_heading": self.section_heading,
            "chunk_id": self.chunk_id,
        }


def estimate_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\b\w+\b|[^\s]", text)) // 1)


def recursive_character_split(text: str, chunk_size_tokens: int, overlap_tokens: int,
                              separators=("\n\n", "\n", ". ", " ")) -> List[str]:
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens cannot be negative")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    # Character approximation: 4 characters per token, a portable approximation
    char_limit = chunk_size_tokens * 4
    overlap_chars = overlap_tokens * 4
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + char_limit)
        if end < len(text):
            cut = -1
            for sep in separators:
                pos = text.rfind(sep, start, end)
                if pos > start:
                    cut = pos + len(sep)
                    break
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def detect_heading(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if len(line) <= 120 and (
            re.match(r"^(?:[A-Z][A-Z0-9 &/.-]{3,}|\d+(?:\.\d+)*\.?\s+[A-Z].*)$", line)
            or re.match(r"^#{1,6}\s+", line)
        ):
            return re.sub(r"^#{1,6}\s+", "", line)
    return ""


def parse_pdf_chunks(pdf_path: str, chunk_size_tokens: int = CHUNK_SIZE_TOKENS,
                     overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
                     min_text_length: int = 20) -> List[Chunk]:
    doc = fitz.open(pdf_path)
    chunks: List[Chunk] = []
    for page_index, page in enumerate(doc):
        text = page.get_text("text").strip()
        if len(text) < min_text_length:
            continue
        page_heading = detect_heading(text)
        section_heading = page_heading
        pieces = recursive_character_split(text, chunk_size_tokens, overlap_tokens)
        for piece_index, piece in enumerate(pieces):
            heading_match = re.search(r"(?m)^([A-Z][A-Za-z0-9 &/.-]{2,30})\s*$", piece)
            if heading_match:
                section_heading = heading_match.group(1).strip()
            digest = hashlib.sha256(
                f"{pdf_path}|{page_index + 1}|{piece_index}|{piece}".encode("utf-8")
            ).hexdigest()[:16]
            chunks.append(Chunk(
                text=piece,
                source_file=pdf_path,
                page=page_index + 1,
                section_heading=section_heading,
                chunk_id=digest,
            ))
    doc.close()
    return chunks
