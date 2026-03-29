"""Image-focused retrieval from vector store."""

from __future__ import annotations

from src.config.settings import RETRIEVAL_TOP_K
from src.document.models import DocumentChunk, ImageData
from src.embedding.embedder import TextEmbedder
from src.embedding.vector_store import InMemoryVectorStore
from src.retrieval.models import RetrievalResult


class ImageRetriever:
    """Retrieve image-containing chunks by semantic similarity."""

    def __init__(
        self,
        vector_store: InMemoryVectorStore,
        embedder: TextEmbedder,
        top_k: int = 0,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k or RETRIEVAL_TOP_K

    def retrieve(self, query: str) -> list[RetrievalResult]:
        """Retrieve image-relevant chunks for a text query."""
        query_vec = self.embedder.embed_text(query)
        raw_results = self.vector_store.search(query_vec, top_k=self.top_k * 2)

        results = []
        rank = 0
        for emb_vec, score in raw_results:
            if emb_vec.has_image:
                chunk = DocumentChunk(
                    chunk_id=emb_vec.chunk_id,
                    doc_id=emb_vec.doc_id,
                    text=emb_vec.text_preview,
                    metadata=emb_vec.metadata,
                )
                results.append(RetrievalResult(
                    chunk=chunk, score=score, source="image", rank=rank,
                ))
                rank += 1
                if rank >= self.top_k:
                    break

        return results

    def retrieve_by_image(self, image: ImageData) -> list[RetrievalResult]:
        """Retrieve using an image's description as the query."""
        query_text = image.description or image.caption or ""
        if not query_text:
            return []
        return self.retrieve(query_text)
