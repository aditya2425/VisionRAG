"""In-memory vector store with cosine similarity search."""

from __future__ import annotations

import json
import math

from src.embedding.models import EmbeddingVector


class InMemoryVectorStore:
    """Simple vector store using cosine similarity."""

    def __init__(self, dimension: int = 256):
        self.dimension = dimension
        self._vectors: dict[str, EmbeddingVector] = {}

    def add(self, vectors: list[EmbeddingVector]) -> None:
        """Add embedding vectors to the store."""
        for v in vectors:
            self._vectors[v.chunk_id] = v

    def search(
        self, query_vector: list[float], top_k: int = 5,
    ) -> list[tuple[EmbeddingVector, float]]:
        """Search for most similar vectors."""
        if not self._vectors:
            return []

        scores: list[tuple[EmbeddingVector, float]] = []
        for vec in self._vectors.values():
            sim = self._cosine_similarity(query_vector, vec.vector)
            scores.append((vec, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def remove(self, chunk_ids: list[str]) -> None:
        """Remove vectors by chunk IDs."""
        for cid in chunk_ids:
            self._vectors.pop(cid, None)

    def size(self) -> int:
        """Number of vectors stored."""
        return len(self._vectors)

    def clear(self) -> None:
        """Remove all vectors."""
        self._vectors.clear()

    def save(self, path: str) -> None:
        """Save store to JSON file."""
        data = []
        for vec in self._vectors.values():
            data.append({
                "chunk_id": vec.chunk_id,
                "doc_id": vec.doc_id,
                "vector": vec.vector,
                "text_preview": vec.text_preview,
                "has_image": vec.has_image,
                "metadata": vec.metadata,
            })
        with open(path, "w") as f:
            json.dump({"dimension": self.dimension, "vectors": data}, f)

    def load(self, path: str) -> None:
        """Load store from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        self.dimension = data.get("dimension", self.dimension)
        self._vectors.clear()
        for item in data.get("vectors", []):
            self._vectors[item["chunk_id"]] = EmbeddingVector(
                chunk_id=item["chunk_id"],
                doc_id=item.get("doc_id", ""),
                vector=item["vector"],
                text_preview=item.get("text_preview", ""),
                has_image=item.get("has_image", False),
                metadata=item.get("metadata", {}),
            )

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b):
            min_len = min(len(a), len(b))
            a, b = a[:min_len], b[:min_len]

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
