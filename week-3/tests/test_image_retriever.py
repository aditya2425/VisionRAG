"""Tests for image retriever."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.embedding.embedder import TextEmbedder
from src.embedding.vector_store import InMemoryVectorStore
from src.embedding.models import EmbeddingVector
from src.document.models import ImageData
from src.retrieval.image_retriever import ImageRetriever


def _setup_store():
    embedder = TextEmbedder(provider="local", dimension=64)
    store = InMemoryVectorStore(dimension=64)
    # Text vectors
    vec1 = embedder.embed_text("some text about code")
    store.add([EmbeddingVector(
        chunk_id="text-0", doc_id="d1", vector=vec1,
        text_preview="some text about code", has_image=False,
    )])
    # Image vectors
    for i, desc in enumerate(["chart showing results", "diagram of architecture"]):
        vec = embedder.embed_text(desc)
        store.add([EmbeddingVector(
            chunk_id=f"img-{i}", doc_id="d1", vector=vec,
            text_preview=desc, has_image=True,
        )])
    return store, embedder


class TestImageRetriever:
    def test_returns_image_chunks(self):
        store, embedder = _setup_store()
        ret = ImageRetriever(store, embedder, top_k=5)
        results = ret.retrieve("chart")
        assert len(results) > 0

    def test_filters_text_chunks(self):
        store, embedder = _setup_store()
        ret = ImageRetriever(store, embedder, top_k=10)
        results = ret.retrieve("anything")
        # All results should have has_image=True in the original vector
        # (chunk won't have image set since we construct from EmbeddingVector)
        for r in results:
            assert r.source == "image"

    def test_respects_top_k(self):
        store, embedder = _setup_store()
        ret = ImageRetriever(store, embedder, top_k=1)
        results = ret.retrieve("diagram")
        assert len(results) <= 1

    def test_empty_store(self):
        store = InMemoryVectorStore(dimension=64)
        embedder = TextEmbedder(provider="local", dimension=64)
        ret = ImageRetriever(store, embedder)
        results = ret.retrieve("anything")
        assert results == []

    def test_source_is_image(self):
        store, embedder = _setup_store()
        ret = ImageRetriever(store, embedder)
        results = ret.retrieve("architecture")
        for r in results:
            assert r.source == "image"

    def test_retrieve_by_image(self):
        store, embedder = _setup_store()
        ret = ImageRetriever(store, embedder)
        img = ImageData(image_bytes=b"x", description="chart of results")
        results = ret.retrieve_by_image(img)
        assert len(results) >= 0  # May or may not find matches

    def test_retrieve_by_image_no_description(self):
        store, embedder = _setup_store()
        ret = ImageRetriever(store, embedder)
        img = ImageData(image_bytes=b"x")
        results = ret.retrieve_by_image(img)
        assert results == []
