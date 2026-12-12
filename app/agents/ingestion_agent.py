"""
Ingestion Agent

Responsibilities:
    - Ingestion raw knowledge sources (documents, code, transcripts, pdfs, audio, images, etc.)
    - Convert content into embeddings
    - Persist embeddings into Qdrant via memory_ops

This agent DOES NOT:
    - Perform retrieval
    - Make recommendations
    - Reason about outputs

It is a pure producer of long-term knowledge memory.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import os


from app.ingestion.audio_parser import parse_audio
from app.ingestion.pdf_parser import parse_pdf
from app.qdrant.collections import DOMAIN_EXAMPLES, RAG_DOCUMENTS
from app.qdrant.memory_ops import upsert_memory
from app.health import health, WINDOWS_MEMORY_REMEDIATION


# Data Models
@dataclass
class IngestionItem:
    # Represents a single ingestible unit
    # Exactly ONE of 'content' or 'image_path' must be provided.
    content: Optional[str] = None
    image_path: Optional[str] = None
    metadata: Dict[str, Any] | None = None


# Ingestion Agent
class IngestionAgent:
    # Agent responsible for ingesting knowledge into the system.
    def __init__(
        self,
        embedding_model_name: str | None = None,
    ):
        self.embedding_model_name = embedding_model_name or os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        self.model = None
        self.model_error: str | None = None
        self.clip_model = None
        self.clip_processor = None
        self.clip_projection = None
        self._torch = None

    def _ensure_text_model(self):
        if self.model is not None:
            return self.model
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.embedding_model_name, device="cpu")
            health.set_component("embedding", "ready", "Text embedding model initialized")
            return self.model
        except Exception as exc:
            self.model_error = str(exc)
            health.set_component("embedding", "failed", f"{exc.__class__.__name__}: {WINDOWS_MEMORY_REMEDIATION}")
            raise RuntimeError(
                "Embedding model unavailable. Free virtual memory/disk paging space "
                "and retry. Original error: " + self.model_error
            ) from exc

    def _embed_image(self, image_path: str) -> List[float]:
        try:
            import torch
            from PIL import Image
            from transformers import CLIPModel, CLIPProcessor

            if self.clip_model is None:
                self._torch = torch
                self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                text_model = self._ensure_text_model()
                embedding_dim = int(text_model.get_sentence_embedding_dimension())
                self.clip_projection = torch.nn.Linear(512, embedding_dim)

            image = Image.open(image_path).convert("RGB")
            inputs = self.clip_processor(images=image, return_tensors="pt")

            with torch.no_grad():
                features = self.clip_model.get_image_features(**inputs)

            features = features / features.norm(dim=-1, keepdim=True)
            projected = self.clip_projection(features)
            projected = projected / projected.norm(dim=-1, keepdim=True)
            return projected.squeeze(0).tolist()
        except Exception as exc:
            raise RuntimeError("Image embedding unavailable: " + str(exc)) from exc

    def ingest_audio(
        self,
        audio_path: str,
        base_metadata: Dict[str, Any],
    ) -> List[str]:
        """
        Ingest audio via speech-to-text + embeddings.
        """
        point_ids: List[str] = []

        segments = parse_audio(audio_path)

        for idx, seg in enumerate(segments):
            vector = self._embed_text(seg["text"])

            payload = {
                "content_type": "audio",
                "source_file": audio_path,
                "segment_index": idx,
                "start_time": seg["start"],
                "end_time": seg["end"],
                "content_preview": seg["text"][:200],
                **base_metadata,
            }

            point_id = upsert_memory(
                collection=RAG_DOCUMENTS,
                vector=vector,
                payload=payload,
            )
            point_ids.append(point_id)

        return point_ids

    def ingest(self, items: List[IngestionItem]) -> List[str]:
        # Ingest a list of items into long-term memory.
        # Returns: List of Qdrant point IDs created.
        point_ids: List[str] = []

        for item in items:
            metadata = item.metadata or {}

            if item.content:
                vector = self._embed_text(item.content)
                payload = {
                    "content-type": "text",
                    **metadata,
                    "content_preview": item.content[:200],
                }

            elif item.image_path:
                vector = self._embed_image(item.image_path)
                payload = {
                    "content_type": "image",
                    **metadata,
                    "image_path": item.image_path,
                }

            else:
                raise ValueError(
                    "IngestionItem must contain either content or image_path"
                )

            # Create a point in Qdrant
            point_id = upsert_memory(
                collection=RAG_DOCUMENTS,
                vector=vector,
                payload=payload,
            )

            point_ids.append(point_id)

        return point_ids

    def ingest_pdf(
        self,
        pdf_path: str,
        base_metadata: Dict[str, Any],
    ) -> List[str]:
        """
        Ingest a PDF using layout-aware block extraction.
        Each block becomes an independent vector.
        """
        point_ids: List[str] = []

        blocks = parse_pdf(pdf_path)

        for block in blocks:
            vector = self._embed_text(block["text"])

            payload = {
                "content_type": "pdf",
                "source_file": block["source_file"],
                "page": block["page"],
                "section_heading": block["section_heading"],
                "chunk_id": block["chunk_id"],
                "block_index": block["block_index"],
                "content_preview": block["text"],
                "text": block["text"],
                **base_metadata,
            }

            point_id = upsert_memory(
                collection=RAG_DOCUMENTS,
                vector=vector,
                payload=payload,
            )

            point_ids.append(point_id)

        return point_ids

    def ingest_domain_seeds(self, items: List[IngestionItem]) -> List[str]:
        point_ids = []

        for item in items:
            embedding = self._embed_text(item.content)

            point_id = upsert_memory(
                collection=DOMAIN_EXAMPLES,
                vector=embedding,
                payload={
                    "seed_text": item.content,
                    "domain": item.metadata.get("domain", "general"),
                    "source": "domain_seed",
                },
            )
            point_ids.append(point_id)

        return point_ids

    def ingest_domain_pdf_seeds(
        self,
        pdf_path: str,
        domain: str,
        max_blocks: int = 5,
    ) -> list[str]:
        """
        Extract short, representative text blocks from a PDF
        and store them as domain classification seeds.
        """
        from app.utils.pdf_utils import extract_pdf_blocks

        blocks = extract_pdf_blocks(pdf_path)
        point_ids = []

        for block in blocks[:max_blocks]:
            text = block["text"].strip()
            if len(text) < 50:
                continue

            embedding = self._embed_text(text)

            point_id = upsert_memory(
                collection=DOMAIN_EXAMPLES,
                vector=embedding,
                payload={
                    "seed_text": text[:300],
                    "domain": domain,
                    "source": "domain_pdf_seed",
                    "page": block.get("page"),
                },
            )

            point_ids.append(point_id)

        return point_ids

    def _embed_text(self, text: str) -> List[float]:
        model = self._ensure_text_model()
        vector = model.encode(text, normalize_embeddings=True)
        return vector.tolist()
