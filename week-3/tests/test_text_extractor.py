"""Tests for text extraction."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.document.text_extractor import TextExtractor


class TestStripMarkdown:
    def test_strips_headers(self):
        ext = TextExtractor()
        result = ext.strip_markdown("# Hello\n## World")
        assert "Hello" in result
        assert "World" in result
        assert "#" not in result

    def test_strips_bold(self):
        ext = TextExtractor()
        result = ext.strip_markdown("This is **bold** text")
        assert "bold" in result
        assert "**" not in result

    def test_strips_links(self):
        ext = TextExtractor()
        result = ext.strip_markdown("[Click here](http://example.com)")
        assert "Click here" in result
        assert "http://" not in result

    def test_strips_images(self):
        ext = TextExtractor()
        result = ext.strip_markdown("![Alt text](image.png)")
        assert "Alt text" in result
        assert "image.png" not in result

    def test_preserves_plain_text(self):
        ext = TextExtractor()
        result = ext.strip_markdown("Just plain text here.")
        assert result == "Just plain text here."

    def test_strips_blockquotes(self):
        ext = TextExtractor()
        result = ext.strip_markdown("> This is a quote")
        assert "This is a quote" in result
        assert result.strip().startswith("This")

    def test_empty_input(self):
        ext = TextExtractor()
        result = ext.strip_markdown("")
        assert result == ""


class TestExtractFromMarkdown:
    def test_extracts_text(self):
        path = tempfile.mktemp(suffix=".md")
        with open(path, "w") as f:
            f.write("# Title\n\nSome **bold** text.")
        try:
            ext = TextExtractor()
            result = ext.extract_from_markdown(path)
            assert "Title" in result
            assert "bold" in result
        finally:
            os.unlink(path)


class TestExtractFromPdf:
    def test_extracts_text(self):
        import fitz
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((50, 50), "PDF text content")
        path = tempfile.mktemp(suffix=".pdf")
        pdf.save(path)
        pdf.close()

        try:
            ext = TextExtractor()
            result = ext.extract_from_pdf(path)
            assert "PDF text content" in result
        finally:
            os.unlink(path)


class TestExtractFromImage:
    def test_no_tesseract_returns_empty(self):
        ext = TextExtractor()
        # If tesseract isn't installed, should return empty string
        if not ext.is_ocr_available():
            result = ext.extract_from_image(b"fake_image_data")
            assert result == ""

    def test_is_ocr_available_returns_bool(self):
        ext = TextExtractor()
        result = ext.is_ocr_available()
        assert isinstance(result, bool)
