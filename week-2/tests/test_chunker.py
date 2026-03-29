"""Tests for document chunker."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.document.chunker import DocumentChunker
from src.document.models import (
    Document, DocumentType, ContentBlock, ContentType, ImageData,
)


def _make_doc(blocks: list[ContentBlock], doc_id: str = "test-doc") -> Document:
    return Document(
        doc_id=doc_id, filename="test.txt",
        doc_type=DocumentType.TEXT, content_blocks=blocks,
    )


class TestChunkShortText:
    def test_single_chunk(self):
        blocks = [ContentBlock(content_type=ContentType.TEXT, text="Short text.")]
        doc = _make_doc(blocks)
        chunker = DocumentChunker(chunk_size=500, chunk_overlap=100)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].text == "Short text."


class TestChunkLongText:
    def test_multiple_chunks(self):
        # Create text longer than chunk_size
        text = ". ".join([f"Sentence number {i}" for i in range(50)])
        blocks = [ContentBlock(content_type=ContentType.TEXT, text=text)]
        doc = _make_doc(blocks)
        chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 1

    def test_overlap_exists(self):
        text = ". ".join([f"Word{i} is here" for i in range(30)])
        blocks = [ContentBlock(content_type=ContentType.TEXT, text=text)]
        doc = _make_doc(blocks)
        chunker = DocumentChunker(chunk_size=80, chunk_overlap=30)
        chunks = chunker.chunk_document(doc)
        if len(chunks) >= 2:
            # Check that consecutive chunks share some text
            words_0 = set(chunks[0].text.split())
            words_1 = set(chunks[1].text.split())
            overlap = words_0 & words_1
            assert len(overlap) > 0


class TestChunkImageBlock:
    def test_image_becomes_chunk(self):
        img = ImageData(image_bytes=b"img", description="A chart")
        blocks = [ContentBlock(content_type=ContentType.IMAGE, image=img)]
        doc = _make_doc(blocks)
        chunker = DocumentChunker()
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].image is not None
        assert chunks[0].text == "A chart"

    def test_image_caption_as_text(self):
        img = ImageData(image_bytes=b"img", caption="My photo")
        blocks = [ContentBlock(content_type=ContentType.IMAGE, image=img)]
        doc = _make_doc(blocks)
        chunker = DocumentChunker()
        chunks = chunker.chunk_document(doc)
        assert chunks[0].text == "My photo"


class TestChunkMixedDocument:
    def test_mixed_text_and_images(self):
        blocks = [
            ContentBlock(content_type=ContentType.TEXT, text="First paragraph.", block_index=0),
            ContentBlock(content_type=ContentType.IMAGE,
                         image=ImageData(image_bytes=b"x", description="diagram"),
                         block_index=1),
            ContentBlock(content_type=ContentType.TEXT, text="Second paragraph.", block_index=2),
        ]
        doc = _make_doc(blocks)
        chunker = DocumentChunker(chunk_size=500)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 3
        assert chunks[1].image is not None


class TestChunkIndexSequential:
    def test_indices_are_sequential(self):
        text = ". ".join([f"Sentence {i}" for i in range(20)])
        blocks = [ContentBlock(content_type=ContentType.TEXT, text=text)]
        doc = _make_doc(blocks)
        chunker = DocumentChunker(chunk_size=80, chunk_overlap=20)
        chunks = chunker.chunk_document(doc)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i


class TestChunkDocId:
    def test_doc_id_propagated(self):
        blocks = [ContentBlock(content_type=ContentType.TEXT, text="Hello.")]
        doc = _make_doc(blocks, doc_id="my-doc-id")
        chunks = DocumentChunker().chunk_document(doc)
        for chunk in chunks:
            assert chunk.doc_id == "my-doc-id"


class TestChunkEmpty:
    def test_empty_document(self):
        doc = _make_doc([])
        chunks = DocumentChunker().chunk_document(doc)
        assert len(chunks) == 0

    def test_empty_text_block(self):
        blocks = [ContentBlock(content_type=ContentType.TEXT, text="   ")]
        doc = _make_doc(blocks)
        chunks = DocumentChunker().chunk_document(doc)
        assert len(chunks) == 0


class TestCustomChunkSize:
    def test_small_chunks(self):
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        blocks = [ContentBlock(content_type=ContentType.TEXT, text=text)]
        doc = _make_doc(blocks)
        chunker = DocumentChunker(chunk_size=30, chunk_overlap=10)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) >= 2
        for chunk in chunks:
            # Each chunk should be reasonably sized
            assert len(chunk.text) > 0


class TestSplitTextOnly:
    def test_split_preserves_all_content(self):
        text = "Alpha. Beta. Gamma. Delta. Epsilon."
        chunker = DocumentChunker(chunk_size=20, chunk_overlap=5)
        parts = chunker._split_text(text)
        # All words should appear in at least one chunk
        all_text = " ".join(parts)
        for word in ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]:
            assert word in all_text
