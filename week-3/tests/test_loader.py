"""Tests for document loader."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.document.loader import DocumentLoader
from src.document.models import DocumentType, ContentType


def _create_temp_text(content: str, suffix: str = ".txt") -> str:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False, encoding="utf-8")
    f.write(content)
    f.close()
    return f.name


def _create_temp_image(width: int = 10, height: int = 10, suffix: str = ".png") -> str:
    from PIL import Image
    import io
    img = Image.new("RGB", (width, height), color="red")
    f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    img.save(f, format=suffix.lstrip(".").upper() if suffix != ".jpg" else "JPEG")
    f.close()
    return f.name


class TestDetectType:
    def test_pdf(self):
        loader = DocumentLoader()
        assert loader._detect_type("doc.pdf") == DocumentType.PDF

    def test_png(self):
        loader = DocumentLoader()
        assert loader._detect_type("image.png") == DocumentType.IMAGE

    def test_jpg(self):
        loader = DocumentLoader()
        assert loader._detect_type("photo.jpg") == DocumentType.IMAGE

    def test_jpeg(self):
        loader = DocumentLoader()
        assert loader._detect_type("photo.jpeg") == DocumentType.IMAGE

    def test_markdown(self):
        loader = DocumentLoader()
        assert loader._detect_type("readme.md") == DocumentType.MARKDOWN

    def test_text(self):
        loader = DocumentLoader()
        assert loader._detect_type("notes.txt") == DocumentType.TEXT

    def test_unknown_raises(self):
        loader = DocumentLoader()
        try:
            loader._detect_type("file.xyz")
            assert False, "Should have raised"
        except ValueError:
            pass


class TestLoadText:
    def test_load_text_file(self):
        path = _create_temp_text("Hello, World!")
        try:
            loader = DocumentLoader()
            doc = loader.load(path)
            assert doc.doc_type == DocumentType.TEXT
            assert doc.raw_text == "Hello, World!"
            assert len(doc.content_blocks) == 1
            assert doc.content_blocks[0].content_type == ContentType.TEXT
        finally:
            os.unlink(path)

    def test_load_preserves_content(self):
        content = "Line 1\nLine 2\nLine 3"
        path = _create_temp_text(content)
        try:
            doc = DocumentLoader().load(path)
            assert doc.raw_text == content
        finally:
            os.unlink(path)

    def test_load_sets_filename(self):
        path = _create_temp_text("test")
        try:
            doc = DocumentLoader().load(path)
            assert doc.filename == os.path.basename(path)
        finally:
            os.unlink(path)


class TestLoadMarkdown:
    def test_markdown_no_images(self):
        path = _create_temp_text("# Hello\n\nSome text here.", suffix=".md")
        try:
            doc = DocumentLoader().load(path)
            assert doc.doc_type == DocumentType.MARKDOWN
            assert len(doc.content_blocks) >= 1
            assert "Hello" in doc.raw_text or "Some text" in doc.raw_text
        finally:
            os.unlink(path)

    def test_markdown_with_image_ref(self):
        # Create an image file
        img_path = _create_temp_image()
        img_name = os.path.basename(img_path)

        # Create markdown that references the image
        md_content = f"# Title\n\nSome text.\n\n![My Image]({img_name})\n\nMore text."
        md_path = os.path.join(os.path.dirname(img_path), "test.md")
        with open(md_path, "w") as f:
            f.write(md_content)

        try:
            doc = DocumentLoader().load(md_path)
            assert doc.doc_type == DocumentType.MARKDOWN
            has_image = any(b.content_type == ContentType.IMAGE for b in doc.content_blocks)
            assert has_image
        finally:
            os.unlink(md_path)
            os.unlink(img_path)


class TestLoadImage:
    def test_load_png(self):
        path = _create_temp_image(suffix=".png")
        try:
            doc = DocumentLoader().load(path)
            assert doc.doc_type == DocumentType.IMAGE
            assert len(doc.content_blocks) == 1
            assert doc.content_blocks[0].content_type == ContentType.IMAGE
            assert doc.content_blocks[0].image is not None
        finally:
            os.unlink(path)

    def test_load_jpg(self):
        path = _create_temp_image(suffix=".jpg")
        try:
            doc = DocumentLoader().load(path)
            assert doc.doc_type == DocumentType.IMAGE
            assert doc.content_blocks[0].image is not None
        finally:
            os.unlink(path)

    def test_image_has_dimensions(self):
        path = _create_temp_image(width=50, height=30, suffix=".png")
        try:
            doc = DocumentLoader().load(path)
            img = doc.content_blocks[0].image
            assert img.width == 50
            assert img.height == 30
        finally:
            os.unlink(path)

    def test_image_has_bytes(self):
        path = _create_temp_image(suffix=".png")
        try:
            doc = DocumentLoader().load(path)
            assert len(doc.content_blocks[0].image.image_bytes) > 0
        finally:
            os.unlink(path)


class TestLoadPdf:
    def test_load_pdf(self):
        import fitz
        # Create a simple PDF
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((50, 50), "Hello PDF World")
        path = tempfile.mktemp(suffix=".pdf")
        pdf.save(path)
        pdf.close()

        try:
            doc = DocumentLoader().load(path)
            assert doc.doc_type == DocumentType.PDF
            assert "Hello PDF World" in doc.raw_text
            assert len(doc.content_blocks) >= 1
        finally:
            os.unlink(path)


class TestLoadErrors:
    def test_nonexistent_raises(self):
        loader = DocumentLoader()
        try:
            loader.load("/nonexistent/file.txt")
            assert False, "Should have raised"
        except FileNotFoundError:
            pass
