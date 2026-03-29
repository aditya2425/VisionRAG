"""Text embedding generation."""

from __future__ import annotations

import hashlib
import math

from src.config.settings import EMBEDDING_PROVIDER, EMBEDDING_MODEL, EMBEDDING_DIMENSION
from src.document.models import DocumentChunk
from src.embedding.models import EmbeddingVector


class TextEmbedder:
    """Generate text embeddings via API or local fallback."""

    def __init__(
        self,
        provider: str = "",
        model: str = "",
        dimension: int = 0,
    ):
        self.provider = provider or EMBEDDING_PROVIDER
        self.model = model or EMBEDDING_MODEL
        self.dimension = dimension or EMBEDDING_DIMENSION

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text string."""
        if self.provider == "openai":
            try:
                return self._call_openai_embedding([text])[0]
            except Exception:
                return self._local_fallback(text)
        return self._local_fallback(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts."""
        if self.provider == "openai":
            try:
                return self._call_openai_embedding(texts)
            except Exception:
                return [self._local_fallback(t) for t in texts]
        return [self._local_fallback(t) for t in texts]

    def embed_chunks(self, chunks: list[DocumentChunk]) -> list[EmbeddingVector]:
        """Embed document chunks, returning EmbeddingVector objects."""
        texts = []
        for chunk in chunks:
            text = chunk.text or ""
            if chunk.image and chunk.image.description:
                text = chunk.image.description
            texts.append(text)

        vectors = self.embed_batch(texts)
        results = []
        for chunk, vec, text in zip(chunks, vectors, texts):
            results.append(EmbeddingVector(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                vector=vec,
                text_preview=text[:100],
                has_image=chunk.image is not None,
                metadata=chunk.metadata.copy(),
            ))
        return results

    def _call_openai_embedding(self, texts: list[str]) -> list[list[float]]:
        """Call OpenAI embeddings API."""
        from openai import OpenAI
        from src.config.settings import OPENAI_API_KEY
        client = OpenAI(api_key=OPENAI_API_KEY)
        resp = client.embeddings.create(model=self.model, input=texts)
        return [item.embedding[:self.dimension] for item in resp.data]

    def _local_fallback(self, text: str) -> list[float]:
        """Deterministic hash-based embedding for testing without API."""
        # Create a deterministic vector from text hash
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        # Convert hex chars to floats
        raw = []
        for i in range(0, len(h), 2):
            raw.append(int(h[i:i + 2], 16) / 255.0)

        # Extend or truncate to desired dimension
        vector = []
        for i in range(self.dimension):
            idx = i % len(raw)
            # Add variation based on position
            val = raw[idx] * math.cos(i * 0.1 + raw[idx % len(raw)])
            vector.append(val)

        # Normalize
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector
