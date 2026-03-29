"""Tests for in-memory vector store."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.embedding.vector_store import InMemoryVectorStore
from src.embedding.models import EmbeddingVector


def _make_vec(chunk_id: str, vector: list[float], **kwargs) -> EmbeddingVector:
    return EmbeddingVector(chunk_id=chunk_id, vector=vector, **kwargs)


class TestAddAndSize:
    def test_add(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([_make_vec("c1", [1.0, 0.0, 0.0])])
        assert store.size() == 1

    def test_add_multiple(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([
            _make_vec("c1", [1.0, 0.0, 0.0]),
            _make_vec("c2", [0.0, 1.0, 0.0]),
        ])
        assert store.size() == 2

    def test_duplicate_overwrites(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([_make_vec("c1", [1.0, 0.0, 0.0])])
        store.add([_make_vec("c1", [0.0, 1.0, 0.0])])
        assert store.size() == 1


class TestSearch:
    def test_returns_top_k(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([
            _make_vec("c1", [1.0, 0.0, 0.0]),
            _make_vec("c2", [0.0, 1.0, 0.0]),
            _make_vec("c3", [0.0, 0.0, 1.0]),
        ])
        results = store.search([1.0, 0.0, 0.0], top_k=2)
        assert len(results) == 2

    def test_scores_descending(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([
            _make_vec("c1", [1.0, 0.0, 0.0]),
            _make_vec("c2", [0.5, 0.5, 0.0]),
        ])
        results = store.search([1.0, 0.0, 0.0], top_k=2)
        assert results[0][1] >= results[1][1]

    def test_exact_match_highest(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([
            _make_vec("exact", [1.0, 0.0, 0.0]),
            _make_vec("diff", [0.0, 1.0, 0.0]),
        ])
        results = store.search([1.0, 0.0, 0.0], top_k=2)
        assert results[0][0].chunk_id == "exact"
        assert abs(results[0][1] - 1.0) < 0.001

    def test_empty_store(self):
        store = InMemoryVectorStore(dimension=3)
        results = store.search([1.0, 0.0, 0.0])
        assert results == []

    def test_k_greater_than_size(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([_make_vec("c1", [1.0, 0.0, 0.0])])
        results = store.search([1.0, 0.0, 0.0], top_k=10)
        assert len(results) == 1


class TestRemoveAndClear:
    def test_remove(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([
            _make_vec("c1", [1.0, 0.0, 0.0]),
            _make_vec("c2", [0.0, 1.0, 0.0]),
        ])
        store.remove(["c1"])
        assert store.size() == 1

    def test_clear(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([_make_vec("c1", [1.0, 0.0, 0.0])])
        store.clear()
        assert store.size() == 0


class TestSaveLoad:
    def test_roundtrip(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([
            _make_vec("c1", [1.0, 0.0, 0.0], doc_id="d1"),
            _make_vec("c2", [0.0, 1.0, 0.0], doc_id="d1"),
        ])
        path = tempfile.mktemp(suffix=".json")
        try:
            store.save(path)
            store2 = InMemoryVectorStore(dimension=3)
            store2.load(path)
            assert store2.size() == 2
        finally:
            os.unlink(path)

    def test_preserves_search(self):
        store = InMemoryVectorStore(dimension=3)
        store.add([_make_vec("c1", [1.0, 0.0, 0.0])])
        path = tempfile.mktemp(suffix=".json")
        try:
            store.save(path)
            store2 = InMemoryVectorStore()
            store2.load(path)
            results = store2.search([1.0, 0.0, 0.0], top_k=1)
            assert len(results) == 1
            assert results[0][0].chunk_id == "c1"
        finally:
            os.unlink(path)


class TestCosineSimilarity:
    def test_identical(self):
        sim = InMemoryVectorStore._cosine_similarity([1.0, 0.0], [1.0, 0.0])
        assert abs(sim - 1.0) < 0.001

    def test_orthogonal(self):
        sim = InMemoryVectorStore._cosine_similarity([1.0, 0.0], [0.0, 1.0])
        assert abs(sim) < 0.001

    def test_opposite(self):
        sim = InMemoryVectorStore._cosine_similarity([1.0, 0.0], [-1.0, 0.0])
        assert abs(sim - (-1.0)) < 0.001
