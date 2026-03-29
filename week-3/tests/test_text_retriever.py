"""Tests for text retriever."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.embedding.embedder import TextEmbedder
from src.embedding.vector_store import InMemoryVectorStore
from src.embedding.models import EmbeddingVector
from src.retrieval.text_retriever import TextRetriever


def _setup_store():
    embedder = TextEmbedder(provider="local", dimension=64)
    store = InMemoryVectorStore(dimension=64)
    # Add some text-only vectors
    texts = ["machine learning algorithms", "python programming", "data science tools"]
    for i, text in enumerate(texts):
        vec = embedder.embed_text(text)
        store.add([EmbeddingVector(
            chunk_id=f"text-{i}", doc_id="d1", vector=vec,
            text_preview=text, has_image=False,
        )])
    # Add an image vector
    img_vec = embedder.embed_text("chart of results")
    store.add([EmbeddingVector(
        chunk_id="img-0", doc_id="d1", vector=img_vec,
        text_preview="chart of results", has_image=True,
    )])
    return store, embedder


class TestTextRetriever:
    def test_returns_results(self):
        store, embedder = _setup_store()
        ret = TextRetriever(store, embedder, top_k=3)
        results = ret.retrieve("machine learning")
        assert len(results) > 0

    def test_respects_top_k(self):
        store, embedder = _setup_store()
        ret = TextRetriever(store, embedder, top_k=2)
        results = ret.retrieve("programming")
        assert len(results) <= 2

    def test_text_only_chunks(self):
        store, embedder = _setup_store()
        ret = TextRetriever(store, embedder, top_k=10)
        results = ret.retrieve("data")
        for r in results:
            assert r.chunk.image is None

    def test_empty_store(self):
        store = InMemoryVectorStore(dimension=64)
        embedder = TextEmbedder(provider="local", dimension=64)
        ret = TextRetriever(store, embedder)
        results = ret.retrieve("anything")
        assert results == []

    def test_scores_populated(self):
        store, embedder = _setup_store()
        ret = TextRetriever(store, embedder, top_k=3)
        results = ret.retrieve("python")
        for r in results:
            assert isinstance(r.score, float)

    def test_source_is_text(self):
        store, embedder = _setup_store()
        ret = TextRetriever(store, embedder)
        results = ret.retrieve("algorithms")
        for r in results:
            assert r.source == "text"
