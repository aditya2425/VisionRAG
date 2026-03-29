"""RAG pipeline data models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ContextItem:
    """A single item in the RAG context."""
    chunk_id: str = ""
    text: str = ""
    source_doc: str = ""
    page_number: int | None = None
    has_image: bool = False
    image_description: str = ""
    relevance_score: float = 0.0


@dataclass
class RAGContext:
    """Assembled context for RAG generation."""
    items: list[ContextItem] = field(default_factory=list)
    total_text_length: int = 0
    image_count: int = 0
    source_documents: list[str] = field(default_factory=list)


@dataclass
class Citation:
    """A citation reference in the response."""
    chunk_id: str = ""
    doc_id: str = ""
    filename: str = ""
    page_number: int | None = None
    is_image: bool = False
    text_snippet: str = ""


@dataclass
class RAGResponse:
    """Complete RAG pipeline response."""
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    context: RAGContext = field(default_factory=RAGContext)
    query: str = ""
    generation_time_ms: float = 0.0
    retrieval_time_ms: float = 0.0
    model: str = ""

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "query": self.query,
            "model": self.model,
            "generation_time_ms": self.generation_time_ms,
            "retrieval_time_ms": self.retrieval_time_ms,
            "citation_count": len(self.citations),
            "context_items": len(self.context.items),
            "source_documents": self.context.source_documents,
        }
