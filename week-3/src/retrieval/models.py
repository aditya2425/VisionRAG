"""Retrieval data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.document.models import DocumentChunk


class QueryType(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    HYBRID = "hybrid"


@dataclass
class RetrievalResult:
    """A single retrieval result."""
    chunk: DocumentChunk
    score: float = 0.0
    source: str = "text"  # "text", "image", "hybrid"
    rank: int = 0


@dataclass
class QueryResult:
    """Complete result of a retrieval query."""
    query: str = ""
    results: list[RetrievalResult] = field(default_factory=list)
    total_candidates: int = 0
    retrieval_time_ms: float = 0.0
