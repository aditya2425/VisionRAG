"""Build RAG context from retrieval results."""

from __future__ import annotations

from src.config.settings import RAG_MAX_CONTEXT_TOKENS, RAG_MAX_IMAGES_IN_CONTEXT
from src.retrieval.models import QueryResult
from src.rag.models import ContextItem, RAGContext, Citation


class ContextBuilder:
    """Build context for RAG generation from retrieval results."""

    def __init__(
        self,
        max_context_tokens: int = 0,
        max_images: int = 0,
    ):
        self.max_context_tokens = max_context_tokens or RAG_MAX_CONTEXT_TOKENS
        self.max_images = max_images or RAG_MAX_IMAGES_IN_CONTEXT

    def build(self, query_result: QueryResult) -> RAGContext:
        """Build RAG context from retrieval results."""
        items: list[ContextItem] = []
        total_tokens = 0
        image_count = 0
        source_docs: set[str] = set()

        for result in query_result.results:
            chunk = result.chunk
            text = chunk.text or ""
            estimated_tokens = self._estimate_tokens(text)

            # Check token limit
            if total_tokens + estimated_tokens > self.max_context_tokens:
                break

            has_image = chunk.image is not None
            image_desc = ""
            if has_image:
                if image_count >= self.max_images:
                    continue
                image_count += 1
                if chunk.image and chunk.image.description:
                    image_desc = chunk.image.description

            items.append(ContextItem(
                chunk_id=chunk.chunk_id,
                text=text,
                source_doc=chunk.doc_id,
                page_number=chunk.page_number,
                has_image=has_image,
                image_description=image_desc,
                relevance_score=result.score,
            ))
            total_tokens += estimated_tokens
            source_docs.add(chunk.doc_id)

        return RAGContext(
            items=items,
            total_text_length=sum(len(item.text) for item in items),
            image_count=image_count,
            source_documents=sorted(source_docs),
        )

    def format_for_prompt(self, context: RAGContext) -> str:
        """Format context items into a prompt string."""
        parts: list[str] = []
        for i, item in enumerate(context.items, 1):
            marker = f"[Source {i}]"
            if item.has_image and item.image_description:
                parts.append(f"{marker} [Image: {item.image_description}]")
            if item.text:
                parts.append(f"{marker} {item.text}")
        return "\n\n".join(parts)

    def extract_citations(self, context: RAGContext) -> list[Citation]:
        """Build citation objects from context items."""
        citations = []
        for item in context.items:
            citations.append(Citation(
                chunk_id=item.chunk_id,
                doc_id=item.source_doc,
                page_number=item.page_number,
                is_image=item.has_image,
                text_snippet=item.text[:100] if item.text else "",
            ))
        return citations

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (~4 chars per token)."""
        return max(1, len(text) // 4)
