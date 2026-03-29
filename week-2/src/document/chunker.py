"""Document chunking for embedding and retrieval."""

from __future__ import annotations

import re

from src.config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from src.document.models import (
    Document, DocumentChunk, ContentBlock, ContentType,
)


class DocumentChunker:
    """Split documents into chunks for embedding."""

    def __init__(self, chunk_size: int = 0, chunk_overlap: int = 0):
        self.chunk_size = chunk_size or CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or CHUNK_OVERLAP

    def chunk_document(self, document: Document) -> list[DocumentChunk]:
        """Split a document into chunks."""
        chunks: list[DocumentChunk] = []
        chunk_idx = 0

        for block in document.content_blocks:
            if block.content_type == ContentType.IMAGE:
                chunk = self._create_image_chunk(block, document.doc_id, chunk_idx)
                chunks.append(chunk)
                chunk_idx += 1
            elif block.content_type == ContentType.TEXT and block.text.strip():
                text_parts = self._split_text(block.text)
                for part in text_parts:
                    chunks.append(DocumentChunk(
                        doc_id=document.doc_id,
                        text=part,
                        chunk_index=chunk_idx,
                        page_number=block.page_number,
                        metadata=block.metadata.copy(),
                    ))
                    chunk_idx += 1

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Split text into chunks with sentence awareness and overlap."""
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks: list[str] = []
        current_chunk: list[str] = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if current_length + len(sentence) > self.chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                # Keep overlap
                overlap_chars = 0
                overlap_sentences: list[str] = []
                for s in reversed(current_chunk):
                    if overlap_chars + len(s) > self.chunk_overlap:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_chars += len(s) + 1
                current_chunk = overlap_sentences
                current_length = sum(len(s) + 1 for s in current_chunk)

            current_chunk.append(sentence)
            current_length += len(sentence) + 1

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return [c for c in chunks if c.strip()]

    def _create_image_chunk(
        self, block: ContentBlock, doc_id: str, index: int,
    ) -> DocumentChunk:
        """Create a chunk from an image content block."""
        text = ""
        if block.image and block.image.description:
            text = block.image.description
        elif block.image and block.image.caption:
            text = block.image.caption
        elif block.text:
            text = block.text

        return DocumentChunk(
            doc_id=doc_id,
            text=text,
            image=block.image,
            chunk_index=index,
            page_number=block.page_number,
            metadata=block.metadata.copy(),
        )
