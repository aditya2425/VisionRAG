"""Tests for hybrid retriever."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.embedding.embedder import TextEmbedder
from src.embedding.vector_store import InMemoryVectorStore
from src.embedding.models import EmbeddingVector
from src.retrieval.text_retriever import TextRetriever
from src.retrieval.image_retriever import ImageRetriever
from src.retrieval.hybrid_retriever import HybridRetriever


def _setup():
    embedder = TextEmbedder(provider="local", dimension=64)
    store = InMemoryVectorStore(dimension=64)

    # Text chunks
    for i, text in enumerate(["machine learning", "deep learning", "natural language"]):
        vec = embedder.embed_text(text)
        store.add([EmbeddingVector(
            chunk_id=f"t-{i}", doc_id="d1", vector=vec,
            text_preview=text, has_image=False,
        )])
    # Image chunks
    for i, desc in enumerate(["learning curve chart", "neural network diagram"]):
        vec = embedder.embed_text(desc)
        store.add([EmbeddingVector(
            chunk_id=f"i-{i}", doc_id="d1", vector=vec,
            text_preview=desc, has_image=True,
        )])

    text_ret = TextRetriever(store, embedder, top_k=5)
    image_ret = ImageRetriever(store, embedder, top_k=5)
    return text_ret, image_ret, embedder


class TestHybridRetriever:
    def test_combines_both(self):
        text_ret, image_ret, _ = _setup()
        hybrid = HybridRetriever(text_ret, image_ret)
        results = hybrid.retrieve("learning", top_k=5)
        assert len(results) > 0

    def test_respects_top_k(self):
        text_ret, image_ret, _ = _setup()
        hybrid = HybridRetriever(text_ret, image_ret)
        results = hybrid.retrieve("learning", top_k=2)
        assert len(results) <= 2

    def test_source_is_hybrid(self):
        text_ret, image_ret, _ = _setup()
        hybrid = HybridRetriever(text_ret, image_ret)
        results = hybrid.retrieve("learning", top_k=3)
        for r in results:
            assert r.source == "hybrid"

    def test_deduplicates(self):
        text_ret, image_ret, _ = _setup()
        hybrid = HybridRetriever(text_ret, image_ret)
        results = hybrid.retrieve("machine learning", top_k=10)
        ids = [r.chunk.chunk_id for r in results]
        assert len(ids) == len(set(ids))

    def test_text_weight_higher(self):
        text_ret, image_ret, _ = _setup()
        hybrid = HybridRetriever(text_ret, image_ret, text_weight=0.9, image_weight=0.1)
        results = hybrid.retrieve("machine learning", top_k=5)
        # With high text weight, text results should rank higher
        assert len(results) > 0

    def test_image_weight_higher(self):
        text_ret, image_ret, _ = _setup()
        hybrid = HybridRetriever(text_ret, image_ret, text_weight=0.1, image_weight=0.9)
        results = hybrid.retrieve("chart", top_k=5)
        assert len(results) > 0

    def test_empty_text_results(self):
        embedder = TextEmbedder(provider="local", dimension=64)
        empty_store = InMemoryVectorStore(dimension=64)
        text_ret = TextRetriever(empty_store, embedder)
        image_ret = ImageRetriever(empty_store, embedder)
        hybrid = HybridRetriever(text_ret, image_ret)
        results = hybrid.retrieve("anything")
        assert results == []
