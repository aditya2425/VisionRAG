"""Tests for RAG context builder."""

import pytest
from src.document.models import DocumentChunk, ImageData
from src.retrieval.models import RetrievalResult, QueryResult
from src.rag.context_builder import ContextBuilder
from src.rag.models import RAGContext, Citation


def _make_chunk(chunk_id="c1", doc_id="d1", text="Some text", image=None, page=None):
    return DocumentChunk(
        chunk_id=chunk_id, doc_id=doc_id, text=text,
        image=image, page_number=page,
    )


def _make_result(chunk, score=0.9, source="text"):
    return RetrievalResult(chunk=chunk, score=score, source=source)


def _make_query_result(results):
    return QueryResult(query="test query", results=results, total_candidates=len(results))


class TestContextBuilderBuild:
    def test_empty_results(self):
        builder = ContextBuilder(max_context_tokens=4000)
        qr = _make_query_result([])
        ctx = builder.build(qr)
        assert ctx.items == []
        assert ctx.total_text_length == 0
        assert ctx.image_count == 0

    def test_single_text_chunk(self):
        builder = ContextBuilder(max_context_tokens=4000)
        chunk = _make_chunk(text="Hello world")
        qr = _make_query_result([_make_result(chunk, 0.95)])
        ctx = builder.build(qr)
        assert len(ctx.items) == 1
        assert ctx.items[0].text == "Hello world"
        assert ctx.items[0].relevance_score == 0.95
        assert ctx.items[0].has_image is False

    def test_multiple_chunks(self):
        builder = ContextBuilder(max_context_tokens=4000)
        results = [
            _make_result(_make_chunk("c1", "d1", "First chunk"), 0.9),
            _make_result(_make_chunk("c2", "d1", "Second chunk"), 0.8),
            _make_result(_make_chunk("c3", "d2", "Third chunk"), 0.7),
        ]
        ctx = builder.build(_make_query_result(results))
        assert len(ctx.items) == 3
        assert sorted(ctx.source_documents) == ["d1", "d2"]

    def test_token_limit_stops_adding(self):
        builder = ContextBuilder(max_context_tokens=10)  # ~40 chars
        results = [
            _make_result(_make_chunk("c1", "d1", "A" * 40), 0.9),  # ~10 tokens
            _make_result(_make_chunk("c2", "d1", "B" * 40), 0.8),  # would exceed
        ]
        ctx = builder.build(_make_query_result(results))
        assert len(ctx.items) == 1

    def test_image_limit(self):
        builder = ContextBuilder(max_context_tokens=40000, max_images=1)
        img = ImageData(image_bytes=b"fake", description="A chart")
        results = [
            _make_result(_make_chunk("c1", "d1", "text1", image=img), 0.9),
            _make_result(_make_chunk("c2", "d1", "text2", image=img), 0.8),
            _make_result(_make_chunk("c3", "d1", "text3"), 0.7),
        ]
        ctx = builder.build(_make_query_result(results))
        # First image accepted, second skipped (continue), third text accepted
        assert ctx.image_count == 1
        assert len(ctx.items) == 2  # c1 + c3

    def test_image_with_description(self):
        builder = ContextBuilder(max_context_tokens=4000, max_images=3)
        img = ImageData(image_bytes=b"fake", description="A flowchart")
        chunk = _make_chunk("c1", "d1", "text", image=img)
        ctx = builder.build(_make_query_result([_make_result(chunk)]))
        assert ctx.items[0].has_image is True
        assert ctx.items[0].image_description == "A flowchart"
        assert ctx.image_count == 1

    def test_image_without_description(self):
        builder = ContextBuilder(max_context_tokens=4000, max_images=3)
        img = ImageData(image_bytes=b"fake")
        chunk = _make_chunk("c1", "d1", "text", image=img)
        ctx = builder.build(_make_query_result([_make_result(chunk)]))
        assert ctx.items[0].has_image is True
        assert ctx.items[0].image_description == ""

    def test_total_text_length(self):
        builder = ContextBuilder(max_context_tokens=4000)
        results = [
            _make_result(_make_chunk("c1", "d1", "Hello"), 0.9),  # 5 chars
            _make_result(_make_chunk("c2", "d1", "World!"), 0.8),  # 6 chars
        ]
        ctx = builder.build(_make_query_result(results))
        assert ctx.total_text_length == 11

    def test_source_documents_sorted(self):
        builder = ContextBuilder(max_context_tokens=4000)
        results = [
            _make_result(_make_chunk("c1", "zebra", "a"), 0.9),
            _make_result(_make_chunk("c2", "alpha", "b"), 0.8),
        ]
        ctx = builder.build(_make_query_result(results))
        assert ctx.source_documents == ["alpha", "zebra"]

    def test_page_number_preserved(self):
        builder = ContextBuilder(max_context_tokens=4000)
        chunk = _make_chunk("c1", "d1", "text", page=5)
        ctx = builder.build(_make_query_result([_make_result(chunk)]))
        assert ctx.items[0].page_number == 5


class TestContextBuilderFormat:
    def test_format_text_only(self):
        builder = ContextBuilder()
        ctx = RAGContext(items=[
            _item("c1", "First paragraph"),
            _item("c2", "Second paragraph"),
        ])
        formatted = builder.format_for_prompt(ctx)
        assert "[Source 1]" in formatted
        assert "[Source 2]" in formatted
        assert "First paragraph" in formatted
        assert "Second paragraph" in formatted

    def test_format_with_image(self):
        builder = ContextBuilder()
        ctx = RAGContext(items=[
            _item("c1", "Text here", has_image=True, image_desc="A chart"),
        ])
        formatted = builder.format_for_prompt(ctx)
        assert "[Source 1] [Image: A chart]" in formatted
        assert "[Source 1] Text here" in formatted

    def test_format_empty(self):
        builder = ContextBuilder()
        ctx = RAGContext(items=[])
        assert builder.format_for_prompt(ctx) == ""

    def test_format_image_no_description(self):
        builder = ContextBuilder()
        ctx = RAGContext(items=[
            _item("c1", "Text", has_image=True, image_desc=""),
        ])
        formatted = builder.format_for_prompt(ctx)
        assert "[Image:" not in formatted
        assert "[Source 1] Text" in formatted


class TestContextBuilderCitations:
    def test_extract_citations(self):
        builder = ContextBuilder()
        ctx = RAGContext(items=[
            _item("c1", "First text", source_doc="d1", page=1),
            _item("c2", "Second text", source_doc="d2", page=3, has_image=True),
        ])
        citations = builder.extract_citations(ctx)
        assert len(citations) == 2
        assert citations[0].chunk_id == "c1"
        assert citations[0].doc_id == "d1"
        assert citations[0].page_number == 1
        assert citations[0].is_image is False
        assert citations[1].is_image is True

    def test_extract_empty(self):
        builder = ContextBuilder()
        assert builder.extract_citations(RAGContext()) == []

    def test_snippet_truncation(self):
        builder = ContextBuilder()
        long_text = "A" * 200
        ctx = RAGContext(items=[_item("c1", long_text)])
        citations = builder.extract_citations(ctx)
        assert len(citations[0].text_snippet) == 100


class TestEstimateTokens:
    def test_estimate(self):
        builder = ContextBuilder()
        assert builder._estimate_tokens("1234") == 1
        assert builder._estimate_tokens("12345678") == 2
        assert builder._estimate_tokens("") == 1  # max(1, 0)

    def test_long_text(self):
        builder = ContextBuilder()
        assert builder._estimate_tokens("A" * 400) == 100


# ── helpers ──────────────────────────────────────────────────

from src.rag.models import ContextItem

def _item(chunk_id="c1", text="", source_doc="d1", page=None,
          has_image=False, image_desc="", score=0.0):
    return ContextItem(
        chunk_id=chunk_id, text=text, source_doc=source_doc,
        page_number=page, has_image=has_image,
        image_description=image_desc, relevance_score=score,
    )
