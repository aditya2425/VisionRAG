"""Query engine orchestrating retrieval and re-ranking."""

from __future__ import annotations

import re
import time

from src.document.models import ImageData
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker, VISUAL_TERMS
from src.retrieval.models import QueryResult, QueryType


class QueryEngine:
    """End-to-end query processing: retrieve + rerank."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        use_reranking: bool = True,
    ) -> QueryResult:
        """Run a text query through the full retrieval pipeline."""
        start = time.time()

        results = self.hybrid_retriever.retrieve(query_text, top_k=top_k * 2 if use_reranking else top_k)

        if use_reranking and results:
            results = self.reranker.rerank(query_text, results)

        elapsed_ms = (time.time() - start) * 1000
        return QueryResult(
            query=query_text,
            results=results[:top_k],
            total_candidates=self.hybrid_retriever.text_retriever.vector_store.size(),
            retrieval_time_ms=elapsed_ms,
        )

    def query_with_image(
        self, image: ImageData, top_k: int = 5,
    ) -> QueryResult:
        """Query using an image's description."""
        query_text = image.description or image.caption or ""
        if not query_text:
            return QueryResult(query="(image query)", results=[])
        return self.query(query_text, top_k=top_k)

    def _detect_query_type(self, query: str) -> QueryType:
        """Heuristic to detect if query is about images."""
        words = set(re.findall(r'\w+', query.lower()))
        if words & VISUAL_TERMS:
            return QueryType.IMAGE
        return QueryType.TEXT
