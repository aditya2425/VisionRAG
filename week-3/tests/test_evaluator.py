"""Tests for RAG evaluator."""

import pytest
from src.document.models import DocumentChunk, ImageData
from src.rag.models import ContextItem, RAGContext, Citation, RAGResponse
from src.evaluation.evaluator import RAGEvaluator


class TestEvaluateRetrieval:
    def test_perfect_retrieval(self):
        evaluator = RAGEvaluator()
        chunks = [
            DocumentChunk(chunk_id="a"), DocumentChunk(chunk_id="b"),
            DocumentChunk(chunk_id="c"),
        ]
        result = evaluator.evaluate_retrieval("query", chunks, {"a", "b", "c"})
        assert result["precision@3"] == 1.0
        assert result["recall@5"] == 1.0
        assert result["mrr"] == 1.0

    def test_no_relevant(self):
        evaluator = RAGEvaluator()
        chunks = [DocumentChunk(chunk_id="a"), DocumentChunk(chunk_id="b")]
        result = evaluator.evaluate_retrieval("query", chunks, {"x", "y"})
        assert result["precision@3"] == 0.0
        assert result["mrr"] == 0.0

    def test_partial_retrieval(self):
        evaluator = RAGEvaluator()
        chunks = [
            DocumentChunk(chunk_id="a"), DocumentChunk(chunk_id="b"),
            DocumentChunk(chunk_id="c"), DocumentChunk(chunk_id="d"),
            DocumentChunk(chunk_id="e"),
        ]
        result = evaluator.evaluate_retrieval("query", chunks, {"a", "c"})
        assert result["precision@3"] == pytest.approx(2 / 3)
        assert result["recall@5"] == 1.0
        assert result["mrr"] == 1.0

    def test_empty_chunks(self):
        evaluator = RAGEvaluator()
        result = evaluator.evaluate_retrieval("query", [], {"a"})
        assert result["precision@3"] == 0.0
        assert result["recall@5"] == 0.0
        assert result["mrr"] == 0.0

    def test_keys_present(self):
        evaluator = RAGEvaluator()
        result = evaluator.evaluate_retrieval("q", [], set())
        assert "precision@3" in result
        assert "precision@5" in result
        assert "recall@5" in result
        assert "mrr" in result


class TestEvaluateResponse:
    def _make_response(self, answer, items, query="test query"):
        ctx = RAGContext(items=items)
        citations = [Citation(chunk_id=f"c{i}") for i in range(len(items))]
        return RAGResponse(answer=answer, context=ctx, citations=citations, query=query)

    def test_basic_evaluation(self):
        evaluator = RAGEvaluator()
        items = [ContextItem(text="Python is a programming language", has_image=False)]
        response = self._make_response(
            "Python is a programming language", items, "What is Python?"
        )
        result = evaluator.evaluate_response("What is Python?", response)
        assert "context_relevance" in result
        assert "answer_faithfulness" in result
        assert "image_coverage" in result
        assert result["citation_count"] == 1
        assert result["context_items"] == 1

    def test_with_images(self):
        evaluator = RAGEvaluator()
        items = [
            ContextItem(text="Neural networks", has_image=True,
                       image_description="Diagram of neural network layers"),
        ]
        response = self._make_response("Neural networks are powerful", items,
                                        "What are neural networks?")
        result = evaluator.evaluate_response("What are neural networks?", response)
        assert result["image_coverage"] > 0.0

    def test_no_images(self):
        evaluator = RAGEvaluator()
        items = [ContextItem(text="Just text content", has_image=False)]
        response = self._make_response("answer", items)
        result = evaluator.evaluate_response("query", response)
        assert result["image_coverage"] == 0.0

    def test_empty_context(self):
        evaluator = RAGEvaluator()
        response = self._make_response("No context answer", [], "query")
        result = evaluator.evaluate_response("query", response)
        assert result["context_items"] == 0
        assert result["citation_count"] == 0

    def test_high_faithfulness(self):
        evaluator = RAGEvaluator()
        text = "Machine learning algorithms process data patterns"
        items = [ContextItem(text=text)]
        response = self._make_response(text, items, "query")
        result = evaluator.evaluate_response("query", response)
        assert result["answer_faithfulness"] > 0.5


class TestEvaluateBatch:
    def test_empty_batch(self):
        evaluator = RAGEvaluator()
        result = evaluator.evaluate_batch([])
        assert result == {"count": 0}

    def test_single_case(self):
        evaluator = RAGEvaluator()
        cases = [{"metrics": {"precision": 0.8, "recall": 0.6}}]
        result = evaluator.evaluate_batch(cases)
        assert result["avg_precision"] == 0.8
        assert result["avg_recall"] == 0.6
        assert result["count"] == 1

    def test_multiple_cases(self):
        evaluator = RAGEvaluator()
        cases = [
            {"metrics": {"precision": 0.8, "recall": 0.6}},
            {"metrics": {"precision": 0.6, "recall": 0.4}},
        ]
        result = evaluator.evaluate_batch(cases)
        assert result["avg_precision"] == pytest.approx(0.7)
        assert result["avg_recall"] == pytest.approx(0.5)
        assert result["count"] == 2

    def test_mixed_metric_keys(self):
        evaluator = RAGEvaluator()
        cases = [
            {"metrics": {"precision": 0.8}},
            {"metrics": {"precision": 0.6, "recall": 0.4}},
        ]
        result = evaluator.evaluate_batch(cases)
        assert result["avg_precision"] == pytest.approx(0.7)
        assert result["avg_recall"] == pytest.approx(0.4)

    def test_non_numeric_ignored(self):
        evaluator = RAGEvaluator()
        cases = [{"metrics": {"precision": 0.8, "model": "gpt-4"}}]
        result = evaluator.evaluate_batch(cases)
        assert "avg_precision" in result
        assert "avg_model" not in result

    def test_no_metrics_key(self):
        evaluator = RAGEvaluator()
        cases = [{"query": "test"}]
        result = evaluator.evaluate_batch(cases)
        assert result["count"] == 1

    def test_integer_values(self):
        evaluator = RAGEvaluator()
        cases = [{"metrics": {"count": 5}}, {"metrics": {"count": 3}}]
        result = evaluator.evaluate_batch(cases)
        assert result["avg_count"] == 4.0


class TestFormatReport:
    def test_basic_report(self):
        evaluator = RAGEvaluator()
        results = {"avg_precision": 0.85, "avg_recall": 0.72, "count": 10}
        report = evaluator.format_report(results)
        assert "RAG Evaluation Report" in report
        assert "avg_precision" in report
        assert "0.8500" in report
        assert "10" in report

    def test_empty_report(self):
        evaluator = RAGEvaluator()
        report = evaluator.format_report({})
        assert "RAG Evaluation Report" in report

    def test_float_formatting(self):
        evaluator = RAGEvaluator()
        report = evaluator.format_report({"score": 0.123456789})
        assert "0.1235" in report  # rounded to 4 decimal places

    def test_sorted_keys(self):
        evaluator = RAGEvaluator()
        results = {"z_metric": 1.0, "a_metric": 2.0}
        report = evaluator.format_report(results)
        a_pos = report.index("a_metric")
        z_pos = report.index("z_metric")
        assert a_pos < z_pos
