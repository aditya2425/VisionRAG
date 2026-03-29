"""Result re-ranking for improved relevance."""

from __future__ import annotations

import re

from src.config.settings import RERANK_TOP_K
from src.retrieval.models import RetrievalResult


VISUAL_TERMS = {
    "image", "photo", "picture", "diagram", "chart", "graph", "figure",
    "screenshot", "illustration", "table", "plot", "visual", "show", "look",
}


class Reranker:
    """Re-rank retrieval results for better relevance."""

    def __init__(self, llm_client=None, top_k: int = 0):
        self.llm_client = llm_client
        self.top_k = top_k or RERANK_TOP_K

    def rerank(
        self, query: str, results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Re-rank results using LLM scoring (falls back to heuristic)."""
        if self.llm_client is not None:
            return self._rerank_with_llm(query, results)
        return self.rerank_heuristic(query, results)

    def rerank_heuristic(
        self, query: str, results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Re-rank using keyword overlap + visual term boosting."""
        if not results:
            return []

        query_is_visual = self._is_visual_query(query)
        scored: list[tuple[RetrievalResult, float]] = []

        for result in results:
            base_score = self._keyword_overlap_score(query, result.chunk.text)
            # Boost image results for visual queries
            if query_is_visual and result.chunk.image is not None:
                base_score += 0.2
            # Combine with original score
            combined = 0.4 * result.score + 0.6 * base_score
            scored.append((result, combined))

        scored.sort(key=lambda x: x[1], reverse=True)
        reranked = []
        for i, (result, score) in enumerate(scored[:self.top_k]):
            result.score = score
            result.rank = i
            reranked.append(result)

        return reranked

    def _rerank_with_llm(
        self, query: str, results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Re-rank using LLM relevance scoring."""
        scored: list[tuple[RetrievalResult, float]] = []
        for result in results:
            score = self._score_with_llm(query, result.chunk.text)
            scored.append((result, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        reranked = []
        for i, (result, score) in enumerate(scored[:self.top_k]):
            result.score = score
            result.rank = i
            reranked.append(result)
        return reranked

    def _score_with_llm(self, query: str, chunk_text: str) -> float:
        """Ask LLM to rate relevance 0-10."""
        prompt = (
            f"Rate the relevance of this text to the query on a scale of 0-10.\n"
            f"Query: {query}\nText: {chunk_text[:500]}\n"
            f"Respond with just a number."
        )
        try:
            resp = self.llm_client.chat(prompt, temperature=0.0)
            return float(resp.strip()) / 10.0
        except (ValueError, AttributeError):
            return 0.5

    def _keyword_overlap_score(self, query: str, text: str) -> float:
        """Compute normalized keyword overlap."""
        query_words = set(re.findall(r'\w+', query.lower()))
        text_words = set(re.findall(r'\w+', text.lower()))
        if not query_words:
            return 0.0
        overlap = query_words & text_words
        return len(overlap) / len(query_words)

    def _is_visual_query(self, query: str) -> bool:
        """Check if the query is about visual content."""
        words = set(re.findall(r'\w+', query.lower()))
        return bool(words & VISUAL_TERMS)
