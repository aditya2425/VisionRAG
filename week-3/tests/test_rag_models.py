"""Tests for RAG pipeline data models."""

import pytest
from src.rag.models import ContextItem, RAGContext, Citation, RAGResponse


class TestContextItem:
    def test_defaults(self):
        item = ContextItem()
        assert item.chunk_id == ""
        assert item.text == ""
        assert item.source_doc == ""
        assert item.page_number is None
        assert item.has_image is False
        assert item.image_description == ""
        assert item.relevance_score == 0.0

    def test_with_values(self):
        item = ContextItem(
            chunk_id="c1", text="hello", source_doc="doc1",
            page_number=2, has_image=True, image_description="A chart",
            relevance_score=0.95,
        )
        assert item.chunk_id == "c1"
        assert item.text == "hello"
        assert item.page_number == 2
        assert item.has_image is True
        assert item.image_description == "A chart"
        assert item.relevance_score == 0.95

    def test_text_item(self):
        item = ContextItem(chunk_id="c1", text="some text", has_image=False)
        assert not item.has_image
        assert item.image_description == ""


class TestRAGContext:
    def test_defaults(self):
        ctx = RAGContext()
        assert ctx.items == []
        assert ctx.total_text_length == 0
        assert ctx.image_count == 0
        assert ctx.source_documents == []

    def test_with_items(self):
        items = [
            ContextItem(chunk_id="c1", text="hello"),
            ContextItem(chunk_id="c2", text="world", has_image=True),
        ]
        ctx = RAGContext(
            items=items, total_text_length=10,
            image_count=1, source_documents=["doc1"],
        )
        assert len(ctx.items) == 2
        assert ctx.image_count == 1
        assert ctx.total_text_length == 10

    def test_empty_context(self):
        ctx = RAGContext(items=[])
        assert ctx.total_text_length == 0
        assert ctx.source_documents == []


class TestCitation:
    def test_defaults(self):
        c = Citation()
        assert c.chunk_id == ""
        assert c.doc_id == ""
        assert c.filename == ""
        assert c.page_number is None
        assert c.is_image is False
        assert c.text_snippet == ""

    def test_with_values(self):
        c = Citation(
            chunk_id="c1", doc_id="d1", filename="test.pdf",
            page_number=3, is_image=True, text_snippet="snippet",
        )
        assert c.filename == "test.pdf"
        assert c.is_image is True
        assert c.page_number == 3

    def test_text_citation(self):
        c = Citation(chunk_id="c1", doc_id="d1", text_snippet="some text")
        assert not c.is_image
        assert c.text_snippet == "some text"


class TestRAGResponse:
    def test_defaults(self):
        r = RAGResponse()
        assert r.answer == ""
        assert r.citations == []
        assert isinstance(r.context, RAGContext)
        assert r.query == ""
        assert r.generation_time_ms == 0.0
        assert r.retrieval_time_ms == 0.0
        assert r.model == ""

    def test_with_values(self):
        citations = [Citation(chunk_id="c1", doc_id="d1")]
        ctx = RAGContext(items=[ContextItem(text="hello")], source_documents=["d1"])
        r = RAGResponse(
            answer="The answer is 42.",
            citations=citations,
            context=ctx,
            query="What is the answer?",
            generation_time_ms=150.0,
            retrieval_time_ms=50.0,
            model="gpt-4o",
        )
        assert r.answer == "The answer is 42."
        assert len(r.citations) == 1
        assert r.model == "gpt-4o"

    def test_to_dict(self):
        citations = [Citation(chunk_id="c1"), Citation(chunk_id="c2")]
        ctx = RAGContext(
            items=[ContextItem(text="a"), ContextItem(text="b")],
            source_documents=["doc1"],
        )
        r = RAGResponse(
            answer="answer", query="query", model="test",
            citations=citations, context=ctx,
            generation_time_ms=100.0, retrieval_time_ms=50.0,
        )
        d = r.to_dict()
        assert d["answer"] == "answer"
        assert d["query"] == "query"
        assert d["model"] == "test"
        assert d["citation_count"] == 2
        assert d["context_items"] == 2
        assert d["source_documents"] == ["doc1"]
        assert d["generation_time_ms"] == 100.0
        assert d["retrieval_time_ms"] == 50.0

    def test_to_dict_empty(self):
        d = RAGResponse().to_dict()
        assert d["citation_count"] == 0
        assert d["context_items"] == 0
        assert d["source_documents"] == []

    def test_independent_contexts(self):
        """Each RAGResponse gets its own context."""
        r1 = RAGResponse()
        r2 = RAGResponse()
        r1.context.items.append(ContextItem(text="only in r1"))
        assert len(r2.context.items) == 0
