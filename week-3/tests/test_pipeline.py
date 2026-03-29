"""Tests for RAG pipeline."""

import pytest
from src.document.models import DocumentChunk
from src.retrieval.models import RetrievalResult, QueryResult
from src.rag.models import ContextItem, RAGContext, Citation, RAGResponse
from src.rag.context_builder import ContextBuilder
from src.rag.generator import ResponseGenerator
from src.rag.pipeline import RAGPipeline


class MockQueryEngine:
    """Mock query engine returning predefined results."""

    def __init__(self, chunks=None):
        self.chunks = chunks or []

    def query(self, query, top_k=5, use_reranking=True):
        results = [
            RetrievalResult(chunk=c, score=0.9 - i * 0.1, source="text", rank=i + 1)
            for i, c in enumerate(self.chunks)
        ]
        return QueryResult(
            query=query, results=results,
            total_candidates=len(results), retrieval_time_ms=10.0,
        )


def _make_chunk(chunk_id, doc_id, text):
    return DocumentChunk(chunk_id=chunk_id, doc_id=doc_id, text=text)


class TestRAGPipelineRun:
    def test_basic_run(self):
        chunks = [
            _make_chunk("c1", "d1", "Python is a programming language."),
            _make_chunk("c2", "d1", "It was created by Guido van Rossum."),
        ]
        engine = MockQueryEngine(chunks)
        builder = ContextBuilder(max_context_tokens=4000)
        generator = ResponseGenerator()
        pipeline = RAGPipeline(engine, builder, generator)

        response = pipeline.run("What is Python?")
        assert isinstance(response, RAGResponse)
        assert response.query == "What is Python?"
        assert response.answer != ""
        assert len(response.citations) == 2
        assert response.retrieval_time_ms == 10.0

    def test_empty_results(self):
        engine = MockQueryEngine([])
        builder = ContextBuilder(max_context_tokens=4000)
        generator = ResponseGenerator()
        pipeline = RAGPipeline(engine, builder, generator)

        response = pipeline.run("Unknown question")
        assert response.answer != ""
        assert len(response.citations) == 0

    def test_context_items_populated(self):
        chunks = [_make_chunk("c1", "d1", "Data science uses statistics.")]
        engine = MockQueryEngine(chunks)
        builder = ContextBuilder(max_context_tokens=4000)
        generator = ResponseGenerator()
        pipeline = RAGPipeline(engine, builder, generator)

        response = pipeline.run("What is data science?")
        assert len(response.context.items) == 1
        assert response.context.items[0].text == "Data science uses statistics."

    def test_multiple_source_docs(self):
        chunks = [
            _make_chunk("c1", "d1", "First doc content."),
            _make_chunk("c2", "d2", "Second doc content."),
        ]
        engine = MockQueryEngine(chunks)
        builder = ContextBuilder(max_context_tokens=4000)
        generator = ResponseGenerator()
        pipeline = RAGPipeline(engine, builder, generator)

        response = pipeline.run("query")
        assert len(response.context.source_documents) == 2

    def test_top_k_passed(self):
        class TrackingEngine:
            def query(self, query, top_k=5, use_reranking=True):
                self.last_top_k = top_k
                self.last_reranking = use_reranking
                return QueryResult(query=query, results=[])

        engine = TrackingEngine()
        pipeline = RAGPipeline(engine, ContextBuilder(), ResponseGenerator())
        pipeline.run("test", top_k=10, use_reranking=False)
        assert engine.last_top_k == 10
        assert engine.last_reranking is False

    def test_response_to_dict(self):
        chunks = [_make_chunk("c1", "d1", "Some content.")]
        engine = MockQueryEngine(chunks)
        pipeline = RAGPipeline(engine, ContextBuilder(max_context_tokens=4000), ResponseGenerator())

        response = pipeline.run("query")
        d = response.to_dict()
        assert "answer" in d
        assert "query" in d
        assert d["context_items"] == 1

    def test_generation_time_zero_for_fallback(self):
        engine = MockQueryEngine([_make_chunk("c1", "d1", "text")])
        pipeline = RAGPipeline(engine, ContextBuilder(max_context_tokens=4000), ResponseGenerator())
        response = pipeline.run("query")
        assert response.generation_time_ms == 0.0  # fallback mode


class TestRAGPipelineWithLLM:
    def test_with_mock_llm(self):
        class MockLLM:
            model = "mock-v1"
            def chat(self, prompt, system="", temperature=0.7):
                return "Generated answer from mock LLM."

        chunks = [_make_chunk("c1", "d1", "Context text here.")]
        engine = MockQueryEngine(chunks)
        generator = ResponseGenerator(llm_client=MockLLM())
        pipeline = RAGPipeline(engine, ContextBuilder(max_context_tokens=4000), generator)

        response = pipeline.run("query")
        assert "Generated answer from mock LLM" in response.answer
        assert response.generation_time_ms >= 0

    def test_model_attribute_extracted(self):
        class MockLLM:
            model = "gpt-4o-test"
            def chat(self, prompt, system="", temperature=0.7):
                return "answer"

        engine = MockQueryEngine([_make_chunk("c1", "d1", "text")])
        generator = ResponseGenerator(llm_client=MockLLM())
        pipeline = RAGPipeline(engine, ContextBuilder(max_context_tokens=4000), generator)

        response = pipeline.run("query")
        assert response.model == "gpt-4o-test"
