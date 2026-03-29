"""Tests for text embedder."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.embedding.embedder import TextEmbedder
from src.document.models import DocumentChunk, ImageData


class TestEmbedText:
    def test_returns_list(self):
        embedder = TextEmbedder(provider="local", dimension=64)
        vec = embedder.embed_text("Hello world")
        assert isinstance(vec, list)
        assert all(isinstance(v, float) for v in vec)

    def test_correct_dimension(self):
        embedder = TextEmbedder(provider="local", dimension=128)
        vec = embedder.embed_text("Test text")
        assert len(vec) == 128

    def test_deterministic(self):
        embedder = TextEmbedder(provider="local", dimension=64)
        v1 = embedder.embed_text("Same text")
        v2 = embedder.embed_text("Same text")
        assert v1 == v2

    def test_different_text_different_vector(self):
        embedder = TextEmbedder(provider="local", dimension=64)
        v1 = embedder.embed_text("Alpha")
        v2 = embedder.embed_text("Beta gamma delta")
        assert v1 != v2


class TestEmbedBatch:
    def test_batch_length(self):
        embedder = TextEmbedder(provider="local", dimension=32)
        vectors = embedder.embed_batch(["a", "b", "c"])
        assert len(vectors) == 3

    def test_batch_dimensions(self):
        embedder = TextEmbedder(provider="local", dimension=32)
        vectors = embedder.embed_batch(["text1", "text2"])
        for vec in vectors:
            assert len(vec) == 32


class TestEmbedChunks:
    def test_empty(self):
        embedder = TextEmbedder(provider="local", dimension=32)
        results = embedder.embed_chunks([])
        assert results == []

    def test_text_chunks(self):
        embedder = TextEmbedder(provider="local", dimension=32)
        chunks = [
            DocumentChunk(chunk_id="c1", doc_id="d1", text="First chunk"),
            DocumentChunk(chunk_id="c2", doc_id="d1", text="Second chunk"),
        ]
        results = embedder.embed_chunks(chunks)
        assert len(results) == 2
        assert results[0].chunk_id == "c1"
        assert results[1].chunk_id == "c2"
        assert len(results[0].vector) == 32

    def test_image_chunk_uses_description(self):
        embedder = TextEmbedder(provider="local", dimension=32)
        img = ImageData(image_bytes=b"x", description="A chart showing data")
        chunks = [DocumentChunk(chunk_id="c1", text="", image=img)]
        results = embedder.embed_chunks(chunks)
        assert results[0].has_image is True
        assert results[0].text_preview == "A chart showing data"

    def test_preserves_ids(self):
        embedder = TextEmbedder(provider="local", dimension=32)
        chunks = [DocumentChunk(chunk_id="abc", doc_id="xyz", text="Test")]
        results = embedder.embed_chunks(chunks)
        assert results[0].chunk_id == "abc"
        assert results[0].doc_id == "xyz"
