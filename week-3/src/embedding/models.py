"""Embedding data models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EmbeddingConfig:
    """Configuration for embedding generation."""
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    dimension: int = 256


@dataclass
class EmbeddingVector:
    """A stored embedding vector with metadata."""
    chunk_id: str = ""
    doc_id: str = ""
    vector: list[float] = field(default_factory=list)
    text_preview: str = ""
    has_image: bool = False
    metadata: dict = field(default_factory=dict)
