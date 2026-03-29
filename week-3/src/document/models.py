"""Core data models for document processing."""

from __future__ import annotations

import base64
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class DocumentType(str, Enum):
    PDF = "pdf"
    IMAGE = "image"
    MARKDOWN = "markdown"
    TEXT = "text"


class ContentType(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"


@dataclass
class ImageData:
    """Binary image data with metadata."""
    image_bytes: bytes
    mime_type: str = "image/png"
    width: int = 0
    height: int = 0
    source_page: int | None = None
    caption: str = ""
    description: str = ""

    def to_dict(self) -> dict:
        return {
            "image_b64": base64.b64encode(self.image_bytes).decode("utf-8"),
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
            "source_page": self.source_page,
            "caption": self.caption,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ImageData:
        return cls(
            image_bytes=base64.b64decode(data["image_b64"]),
            mime_type=data.get("mime_type", "image/png"),
            width=data.get("width", 0),
            height=data.get("height", 0),
            source_page=data.get("source_page"),
            caption=data.get("caption", ""),
            description=data.get("description", ""),
        )


@dataclass
class ContentBlock:
    """A single content block within a document."""
    content_type: ContentType
    text: str = ""
    image: ImageData | None = None
    page_number: int | None = None
    block_index: int = 0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d: dict = {
            "content_type": self.content_type.value,
            "text": self.text,
            "page_number": self.page_number,
            "block_index": self.block_index,
            "metadata": self.metadata,
        }
        if self.image:
            d["image"] = self.image.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict) -> ContentBlock:
        image = None
        if "image" in data:
            image = ImageData.from_dict(data["image"])
        return cls(
            content_type=ContentType(data["content_type"]),
            text=data.get("text", ""),
            image=image,
            page_number=data.get("page_number"),
            block_index=data.get("block_index", 0),
            metadata=data.get("metadata", {}),
        )


@dataclass
class Document:
    """A processed document with content blocks."""
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    filename: str = ""
    doc_type: DocumentType = DocumentType.TEXT
    content_blocks: list[ContentBlock] = field(default_factory=list)
    raw_text: str = ""
    metadata: dict = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "doc_type": self.doc_type.value,
            "content_blocks": [b.to_dict() for b in self.content_blocks],
            "raw_text": self.raw_text,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Document:
        return cls(
            doc_id=data["doc_id"],
            filename=data.get("filename", ""),
            doc_type=DocumentType(data["doc_type"]),
            content_blocks=[ContentBlock.from_dict(b) for b in data.get("content_blocks", [])],
            raw_text=data.get("raw_text", ""),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
        )


@dataclass
class DocumentChunk:
    """A chunk of a document for embedding and retrieval."""
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str = ""
    text: str = ""
    image: ImageData | None = None
    chunk_index: int = 0
    page_number: int | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d: dict = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "metadata": self.metadata,
        }
        if self.image:
            d["image"] = self.image.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict) -> DocumentChunk:
        image = None
        if "image" in data:
            image = ImageData.from_dict(data["image"])
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data.get("doc_id", ""),
            text=data.get("text", ""),
            image=image,
            chunk_index=data.get("chunk_index", 0),
            page_number=data.get("page_number"),
            metadata=data.get("metadata", {}),
        )
