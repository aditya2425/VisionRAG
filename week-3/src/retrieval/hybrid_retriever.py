"""Hybrid retrieval combining text and image results."""

from __future__ import annotations

from src.config.settings import TEXT_WEIGHT, IMAGE_WEIGHT
from src.retrieval.text_retriever import TextRetriever
from src.retrieval.image_retriever import ImageRetriever
from src.retrieval.models import RetrievalResult


class HybridRetriever:
    """Combine text and image retrieval with weighted scoring."""

    def __init__(
        self,
        text_retriever: TextRetriever,
        image_retriever: ImageRetriever,
        text_weight: float = 0.0,
        image_weight: float = 0.0,
    ):
        self.text_retriever = text_retriever
        self.image_retriever = image_retriever
        self.text_weight = text_weight or TEXT_WEIGHT
        self.image_weight = image_weight or IMAGE_WEIGHT

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Retrieve using both text and image retrievers."""
        text_results = self.text_retriever.retrieve(query)
        image_results = self.image_retriever.retrieve(query)
        merged = self._merge_results(text_results, image_results)
        # Re-rank and assign final ranks
        for i, result in enumerate(merged[:top_k]):
            result.rank = i
            result.source = "hybrid"
        return merged[:top_k]

    def _merge_results(
        self,
        text_results: list[RetrievalResult],
        image_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Merge results using Reciprocal Rank Fusion (RRF) with weights."""
        k = 60  # RRF constant
        scores: dict[str, float] = {}
        result_map: dict[str, RetrievalResult] = {}

        for result in text_results:
            cid = result.chunk.chunk_id
            rrf_score = self.text_weight / (k + result.rank + 1)
            scores[cid] = scores.get(cid, 0) + rrf_score
            result_map[cid] = result

        for result in image_results:
            cid = result.chunk.chunk_id
            rrf_score = self.image_weight / (k + result.rank + 1)
            scores[cid] = scores.get(cid, 0) + rrf_score
            if cid not in result_map:
                result_map[cid] = result

        # Sort by combined score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        merged = []
        for cid in sorted_ids:
            result = result_map[cid]
            result.score = scores[cid]
            merged.append(result)

        return self._deduplicate(merged)

    def _deduplicate(self, results: list[RetrievalResult]) -> list[RetrievalResult]:
        """Remove duplicate chunks by ID."""
        seen: set[str] = set()
        deduped: list[RetrievalResult] = []
        for r in results:
            if r.chunk.chunk_id not in seen:
                seen.add(r.chunk.chunk_id)
                deduped.append(r)
        return deduped
