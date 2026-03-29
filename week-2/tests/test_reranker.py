"""Tests for result re-ranker."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.retrieval.reranker import Reranker
from src.retrieval.models import RetrievalResult
from src.document.models import DocumentChunk, ImageData


def _make_result(text: str, score: float = 0.5, rank: int = 0, has_image: bool = False) -> RetrievalResult:
    img = ImageData(image_bytes=b"x") if has_image else None
    chunk = DocumentChunk(text=text, image=img)
    return RetrievalResult(chunk=chunk, score=score, rank=rank)


class TestRerankerHeuristic:
    def test_keyword_overlap(self):
        reranker = Reranker(top_k=3)
        results = [
            _make_result("machine learning algorithms", score=0.5, rank=0),
            _make_result("python web development", score=0.6, rank=1),
        ]
        reranked = reranker.rerank_heuristic("machine learning", results)
        # "machine learning algorithms" should rank higher due to keyword overlap
        assert reranked[0].chunk.text == "machine learning algorithms"

    def test_boosts_images_for_visual_query(self):
        reranker = Reranker(top_k=3)
        results = [
            _make_result("text about charts", score=0.5, rank=0),
            _make_result("a diagram here", score=0.5, rank=1, has_image=True),
        ]
        reranked = reranker.rerank_heuristic("show me the diagram", results)
        # Image result should be boosted for visual query
        assert reranked[0].chunk.image is not None

    def test_respects_top_k(self):
        reranker = Reranker(top_k=2)
        results = [_make_result(f"text {i}", rank=i) for i in range(5)]
        reranked = reranker.rerank_heuristic("text", results)
        assert len(reranked) <= 2

    def test_preserves_all_when_k_large(self):
        reranker = Reranker(top_k=100)
        results = [_make_result(f"text {i}", rank=i) for i in range(3)]
        reranked = reranker.rerank_heuristic("text", results)
        assert len(reranked) == 3

    def test_empty_results(self):
        reranker = Reranker()
        reranked = reranker.rerank_heuristic("query", [])
        assert reranked == []

    def test_single_result(self):
        reranker = Reranker(top_k=5)
        results = [_make_result("only result")]
        reranked = reranker.rerank_heuristic("only", results)
        assert len(reranked) == 1


class TestKeywordOverlap:
    def test_exact_overlap(self):
        reranker = Reranker()
        score = reranker._keyword_overlap_score("hello world", "hello world")
        assert score == 1.0

    def test_no_overlap(self):
        reranker = Reranker()
        score = reranker._keyword_overlap_score("alpha beta", "gamma delta")
        assert score == 0.0

    def test_partial_overlap(self):
        reranker = Reranker()
        score = reranker._keyword_overlap_score("hello world", "hello there")
        assert 0.0 < score < 1.0


class TestIsVisualQuery:
    def test_visual_query(self):
        reranker = Reranker()
        assert reranker._is_visual_query("show me the chart")
        assert reranker._is_visual_query("what does the diagram look like")

    def test_non_visual_query(self):
        reranker = Reranker()
        assert not reranker._is_visual_query("explain the algorithm")
