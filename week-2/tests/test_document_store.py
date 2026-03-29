"""Tests for document storage."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.document.models import Document, DocumentType, DocumentChunk, ImageData
from src.storage.document_store import DocumentStore


def _make_store() -> DocumentStore:
    d = tempfile.mkdtemp()
    return DocumentStore(store_dir=d)


class TestSaveAndLoad:
    def test_roundtrip(self):
        store = _make_store()
        doc = Document(filename="test.txt", raw_text="Hello", doc_type=DocumentType.TEXT)
        doc_id = store.save(doc)
        loaded = store.load(doc_id)
        assert loaded.filename == "test.txt"
        assert loaded.raw_text == "Hello"
        assert loaded.doc_type == DocumentType.TEXT

    def test_preserves_doc_id(self):
        store = _make_store()
        doc = Document(filename="a.txt")
        doc_id = store.save(doc)
        assert doc_id == doc.doc_id

    def test_with_images(self):
        store = _make_store()
        doc = Document(filename="img.txt")
        # Add an image through content blocks
        from src.document.models import ContentBlock, ContentType
        img = ImageData(image_bytes=b"binary_image_data", width=100, height=50)
        doc.content_blocks = [
            ContentBlock(content_type=ContentType.IMAGE, image=img),
        ]
        store.save(doc)
        loaded = store.load(doc.doc_id)
        assert loaded.content_blocks[0].image is not None
        assert loaded.content_blocks[0].image.image_bytes == b"binary_image_data"
        assert loaded.content_blocks[0].image.width == 100


class TestListDocuments:
    def test_empty(self):
        store = _make_store()
        docs = store.list_documents()
        assert len(docs) == 0

    def test_after_save(self):
        store = _make_store()
        doc = Document(filename="a.txt")
        store.save(doc)
        docs = store.list_documents()
        assert len(docs) == 1
        assert docs[0]["filename"] == "a.txt"

    def test_multiple(self):
        store = _make_store()
        store.save(Document(filename="a.txt"))
        store.save(Document(filename="b.txt"))
        docs = store.list_documents()
        assert len(docs) == 2

    def test_returns_metadata(self):
        store = _make_store()
        doc = Document(filename="test.md", doc_type=DocumentType.MARKDOWN)
        store.save(doc)
        docs = store.list_documents()
        assert docs[0]["doc_type"] == "markdown"
        assert "created_at" in docs[0]


class TestDelete:
    def test_delete_existing(self):
        store = _make_store()
        doc = Document(filename="a.txt")
        store.save(doc)
        result = store.delete(doc.doc_id)
        assert result is True
        assert len(store.list_documents()) == 0

    def test_delete_nonexistent(self):
        store = _make_store()
        result = store.delete("nonexistent-id")
        assert result is False


class TestLoadErrors:
    def test_load_nonexistent(self):
        store = _make_store()
        try:
            store.load("nonexistent-id")
            assert False, "Should have raised"
        except FileNotFoundError:
            pass


class TestChunks:
    def test_save_and_load_chunks(self):
        store = _make_store()
        chunks = [
            DocumentChunk(doc_id="doc1", text="Chunk 1", chunk_index=0),
            DocumentChunk(doc_id="doc1", text="Chunk 2", chunk_index=1),
        ]
        store.save_chunks(chunks)
        loaded = store.load_chunks("doc1")
        assert len(loaded) == 2
        assert loaded[0].text == "Chunk 1"
        assert loaded[1].text == "Chunk 2"

    def test_load_nonexistent_chunks(self):
        store = _make_store()
        chunks = store.load_chunks("nonexistent")
        assert chunks == []

    def test_chunks_with_images(self):
        store = _make_store()
        img = ImageData(image_bytes=b"img_data", width=20)
        chunks = [DocumentChunk(doc_id="doc2", text="Image chunk", image=img)]
        store.save_chunks(chunks)
        loaded = store.load_chunks("doc2")
        assert loaded[0].image is not None
        assert loaded[0].image.width == 20

    def test_save_empty_chunks(self):
        store = _make_store()
        store.save_chunks([])  # Should not raise
