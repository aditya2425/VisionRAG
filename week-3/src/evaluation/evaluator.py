"""RAG pipeline evaluator."""

from __future__ import annotations

from src.document.models import DocumentChunk
from src.rag.models import RAGResponse
from src.evaluation.metrics import (
    precision_at_k, recall_at_k, mean_reciprocal_rank,
    ndcg_at_k, context_relevance_score, answer_faithfulness_score,
    image_coverage_score,
)


class RAGEvaluator:
    """Evaluate RAG pipeline quality."""

    def evaluate_retrieval(
        self,
        query: str,
        retrieved_chunks: list[DocumentChunk],
        relevant_ids: set[str],
    ) -> dict:
        """Evaluate retrieval quality."""
        retrieved_ids = [c.chunk_id for c in retrieved_chunks]
        return {
            "precision@3": precision_at_k(relevant_ids, retrieved_ids, 3),
            "precision@5": precision_at_k(relevant_ids, retrieved_ids, 5),
            "recall@5": recall_at_k(relevant_ids, retrieved_ids, 5),
            "mrr": mean_reciprocal_rank(relevant_ids, retrieved_ids),
        }

    def evaluate_response(self, query: str, response: RAGResponse) -> dict:
        """Evaluate response quality."""
        context_text = " ".join(item.text for item in response.context.items)
        image_descs = [
            item.image_description for item in response.context.items
            if item.has_image and item.image_description
        ]
        return {
            "context_relevance": context_relevance_score(query, context_text),
            "answer_faithfulness": answer_faithfulness_score(response.answer, context_text),
            "image_coverage": image_coverage_score(query, image_descs),
            "citation_count": len(response.citations),
            "context_items": len(response.context.items),
        }

    def evaluate_batch(self, test_cases: list[dict]) -> dict:
        """Evaluate over a batch of test cases and aggregate."""
        if not test_cases:
            return {"count": 0}

        all_metrics: dict[str, list[float]] = {}
        for case in test_cases:
            metrics = case.get("metrics", {})
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    all_metrics.setdefault(key, []).append(float(value))

        aggregated: dict[str, float] = {}
        for key, values in all_metrics.items():
            aggregated[f"avg_{key}"] = sum(values) / len(values) if values else 0.0

        aggregated["count"] = len(test_cases)
        return aggregated

    def format_report(self, results: dict) -> str:
        """Format evaluation results as a readable report."""
        lines = ["=== RAG Evaluation Report ===", ""]
        for key, value in sorted(results.items()):
            if isinstance(value, float):
                lines.append(f"  {key:30s}  {value:.4f}")
            else:
                lines.append(f"  {key:30s}  {value}")
        lines.append("")
        return "\n".join(lines)
