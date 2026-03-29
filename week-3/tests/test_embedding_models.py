"""Tests for embedding data models."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.embedding.models import EmbeddingVector, EmbeddingConfig


class TestEmbeddingConfig:
    def test_defaults(self):
        c = EmbeddingConfig()
        assert c.provider == "openai"
        assert c.dimension == 256

    def test_custom(self):
        c = EmbeddingConfig(provider="local", model="custom", dimension=128)
        assert c.provider == "local"
        assert c.dimension == 128


class TestEmbeddingVector:
    def test_defaults(self):
        v = EmbeddingVector()
        assert v.chunk_id == ""
        assert v.vector == []
        assert v.has_image is False

    def test_custom(self):
        v = EmbeddingVector(
            chunk_id="c1", doc_id="d1", vector=[0.1, 0.2],
            text_preview="hello", has_image=True,
        )
        assert v.chunk_id == "c1"
        assert len(v.vector) == 2
        assert v.has_image is True

    def test_metadata(self):
        v = EmbeddingVector(metadata={"page": 1})
        assert v.metadata["page"] == 1
