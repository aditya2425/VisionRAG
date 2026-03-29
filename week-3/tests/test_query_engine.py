"""Tests for query engine."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.embedding.embedder import TextEmbedder
from src.embedding.vector_store import InMemoryVectorStore
from src.embedding.models import EmbeddingVector
from src.retrieval.text_retriever import TextRetriever
from src.retrieval.image_retriever import ImageRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.query_engine import QueryEngine
from src.retrieval.models import QueryResult, QueryType
from src.document.models import ImageData


def _setup_engine():
    embedder = TextEmbedder(provider="local", dimension=64)
    store = InMemoryVectorStore(dimension=64)

    for i, text in enumerate(["machine learning basics", "deep neural networks", "data preprocessing"]):
        vec = embedder.embed_text(text)
        store.add([EmbeddingVector(
            chunk_id=f"c-{i}", doc_id="d1", vector=vec,
            text_preview=text, has_image=False,
        )])

    text_ret = TextRetriever(store, embedder, top_k=5)
    image_ret = ImageRetriever(store, embedder, top_k=5)
    hybrid = HybridRetriever(text_ret, image_ret)
    reranker = Reranker(top_k=3)
    return QueryEngine(hybrid, reranker)


class TestQueryEngine:
    def test_returns_query_result(self):
        engine = _setup_engine()
        result = engine.query("machine learning")
        assert isinstance(result, QueryResult)

    def test_has_timing(self):
        engine = _setup_engine()
        result = engine.query("data")
        assert result.retrieval_time_ms > 0

    def test_with_reranking(self):
        engine = _setup_engine()
        result = engine.query("machine learning", use_reranking=True)
        assert len(result.results) > 0

    def test_without_reranking(self):
        engine = _setup_engine()
        result = engine.query("machine learning", use_reranking=False)
        assert isinstance(result, QueryResult)

    def test_respects_top_k(self):
        engine = _setup_engine()
        result = engine.query("learning", top_k=1)
        assert len(result.results) <= 1

    def test_empty_results(self):
        embedder = TextEmbedder(provider="local", dimension=64)
        empty_store = InMemoryVectorStore(dimension=64)
        text_ret = TextRetriever(empty_store, embedder)
        image_ret = ImageRetriever(empty_store, embedder)
        hybrid = HybridRetriever(text_ret, image_ret)
        reranker = Reranker()
        engine = QueryEngine(hybrid, reranker)
        result = engine.query("anything")
        assert len(result.results) == 0

    def test_query_stores_query_text(self):
        engine = _setup_engine()
        result = engine.query("my test query")
        assert result.query == "my test query"


class TestDetectQueryType:
    def test_text_query(self):
        engine = _setup_engine()
        qt = engine._detect_query_type("explain the algorithm")
        assert qt == QueryType.TEXT

    def test_image_query(self):
        engine = _setup_engine()
        qt = engine._detect_query_type("show me the chart")
        assert qt == QueryType.IMAGE


class TestQueryWithImage:
    def test_with_description(self):
        engine = _setup_engine()
        img = ImageData(image_bytes=b"x", description="machine learning basics")
        result = engine.query_with_image(img)
        assert isinstance(result, QueryResult)

    def test_without_description(self):
        engine = _setup_engine()
        img = ImageData(image_bytes=b"x")
        result = engine.query_with_image(img)
        assert len(result.results) == 0
