"""Tests for document data models."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.document.models import (
    DocumentType, ContentType, ImageData, ContentBlock,
    Document, DocumentChunk,
)


class TestDocumentType:
    def test_values(self):
        assert DocumentType.PDF == "pdf"
        assert DocumentType.IMAGE == "image"
        assert DocumentType.MARKDOWN == "markdown"
        assert DocumentType.TEXT == "text"

    def test_is_string(self):
        assert isinstance(DocumentType.PDF, str)


class TestContentType:
    def test_values(self):
        assert ContentType.TEXT == "text"
        assert ContentType.IMAGE == "image"
        assert ContentType.TABLE == "table"


class TestImageData:
    def test_defaults(self):
        img = ImageData(image_bytes=b"fake")
        assert img.mime_type == "image/png"
        assert img.width == 0
        assert img.caption == ""
        assert img.description == ""

    def test_custom(self):
        img = ImageData(
            image_bytes=b"data", mime_type="image/jpeg",
            width=100, height=200, source_page=1,
            caption="A photo", description="A detailed photo",
        )
        assert img.width == 100
        assert img.source_page == 1

    def test_to_dict(self):
        img = ImageData(image_bytes=b"hello", caption="test")
        d = img.to_dict()
        assert "image_b64" in d
        assert d["caption"] == "test"
        assert d["mime_type"] == "image/png"

    def test_from_dict_roundtrip(self):
        img = ImageData(image_bytes=b"roundtrip", width=50, height=30)
        d = img.to_dict()
        restored = ImageData.from_dict(d)
        assert restored.image_bytes == b"roundtrip"
        assert restored.width == 50
        assert restored.height == 30


class TestContentBlock:
    def test_text_block(self):
        block = ContentBlock(content_type=ContentType.TEXT, text="Hello world")
        assert block.text == "Hello world"
        assert block.image is None

    def test_image_block(self):
        img = ImageData(image_bytes=b"img")
        block = ContentBlock(content_type=ContentType.IMAGE, image=img)
        assert block.image is not None
        assert block.content_type == ContentType.IMAGE

    def test_to_dict(self):
        block = ContentBlock(
            content_type=ContentType.TEXT, text="Test",
            page_number=1, block_index=0,
        )
        d = block.to_dict()
        assert d["content_type"] == "text"
        assert d["text"] == "Test"
        assert d["page_number"] == 1

    def test_to_dict_with_image(self):
        img = ImageData(image_bytes=b"x")
        block = ContentBlock(content_type=ContentType.IMAGE, image=img)
        d = block.to_dict()
        assert "image" in d

    def test_from_dict_roundtrip(self):
        block = ContentBlock(
            content_type=ContentType.TEXT, text="Hello",
            page_number=2, block_index=3,
        )
        d = block.to_dict()
        restored = ContentBlock.from_dict(d)
        assert restored.text == "Hello"
        assert restored.page_number == 2
        assert restored.block_index == 3

    def test_from_dict_with_image(self):
        img = ImageData(image_bytes=b"data", width=10)
        block = ContentBlock(content_type=ContentType.IMAGE, image=img)
        d = block.to_dict()
        restored = ContentBlock.from_dict(d)
        assert restored.image is not None
        assert restored.image.width == 10


class TestDocument:
    def test_defaults(self):
        doc = Document()
        assert doc.doc_id  # UUID generated
        assert doc.doc_type == DocumentType.TEXT
        assert doc.content_blocks == []
        assert doc.created_at  # timestamp generated

    def test_custom(self):
        doc = Document(filename="test.pdf", doc_type=DocumentType.PDF)
        assert doc.filename == "test.pdf"
        assert doc.doc_type == DocumentType.PDF

    def test_to_dict(self):
        doc = Document(filename="test.txt", raw_text="Hello")
        d = doc.to_dict()
        assert d["filename"] == "test.txt"
        assert d["raw_text"] == "Hello"
        assert d["doc_type"] == "text"

    def test_from_dict_roundtrip(self):
        doc = Document(
            filename="test.md", doc_type=DocumentType.MARKDOWN,
            raw_text="# Hello", metadata={"key": "value"},
        )
        d = doc.to_dict()
        restored = Document.from_dict(d)
        assert restored.filename == "test.md"
        assert restored.doc_type == DocumentType.MARKDOWN
        assert restored.raw_text == "# Hello"
        assert restored.metadata["key"] == "value"

    def test_with_content_blocks(self):
        blocks = [
            ContentBlock(content_type=ContentType.TEXT, text="Part 1"),
            ContentBlock(content_type=ContentType.TEXT, text="Part 2"),
        ]
        doc = Document(content_blocks=blocks)
        d = doc.to_dict()
        restored = Document.from_dict(d)
        assert len(restored.content_blocks) == 2

    def test_unique_ids(self):
        doc1 = Document()
        doc2 = Document()
        assert doc1.doc_id != doc2.doc_id


class TestDocumentChunk:
    def test_defaults(self):
        chunk = DocumentChunk()
        assert chunk.chunk_id  # UUID generated
        assert chunk.text == ""
        assert chunk.image is None

    def test_custom(self):
        chunk = DocumentChunk(
            doc_id="doc-1", text="Hello", chunk_index=0, page_number=1,
        )
        assert chunk.doc_id == "doc-1"
        assert chunk.chunk_index == 0

    def test_to_dict(self):
        chunk = DocumentChunk(doc_id="d1", text="Content", chunk_index=2)
        d = chunk.to_dict()
        assert d["doc_id"] == "d1"
        assert d["text"] == "Content"
        assert d["chunk_index"] == 2
        assert "image" not in d

    def test_to_dict_with_image(self):
        img = ImageData(image_bytes=b"img")
        chunk = DocumentChunk(image=img, text="desc")
        d = chunk.to_dict()
        assert "image" in d

    def test_from_dict_roundtrip(self):
        chunk = DocumentChunk(
            doc_id="d1", text="Test", chunk_index=5,
            page_number=3, metadata={"src": "pdf"},
        )
        d = chunk.to_dict()
        restored = DocumentChunk.from_dict(d)
        assert restored.doc_id == "d1"
        assert restored.text == "Test"
        assert restored.chunk_index == 5
        assert restored.page_number == 3

    def test_from_dict_with_image(self):
        img = ImageData(image_bytes=b"x", width=20)
        chunk = DocumentChunk(image=img)
        d = chunk.to_dict()
        restored = DocumentChunk.from_dict(d)
        assert restored.image is not None
        assert restored.image.width == 20
