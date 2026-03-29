"""Tests for image extraction."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.document.image_extractor import ImageExtractor


def _create_temp_image(width: int = 10, height: int = 10, suffix: str = ".png") -> str:
    from PIL import Image
    f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    img = Image.new("RGB", (width, height), color="blue")
    fmt = "PNG" if suffix == ".png" else "JPEG"
    img.save(f, format=fmt)
    f.close()
    return f.name


class TestExtractFromMarkdown:
    def test_no_images(self):
        path = tempfile.mktemp(suffix=".md")
        with open(path, "w") as f:
            f.write("# Hello\n\nNo images here.")
        try:
            ext = ImageExtractor()
            images = ext.extract_from_markdown(path)
            assert len(images) == 0
        finally:
            os.unlink(path)

    def test_with_images(self):
        img_path = _create_temp_image()
        img_name = os.path.basename(img_path)
        md_path = os.path.join(os.path.dirname(img_path), "test.md")
        with open(md_path, "w") as f:
            f.write(f"# Doc\n\n![Photo]({img_name})\n")
        try:
            ext = ImageExtractor()
            images = ext.extract_from_markdown(md_path)
            assert len(images) == 1
            assert images[0].caption == "Photo"
        finally:
            os.unlink(md_path)
            os.unlink(img_path)

    def test_image_has_dimensions(self):
        img_path = _create_temp_image(width=40, height=25)
        img_name = os.path.basename(img_path)
        md_path = os.path.join(os.path.dirname(img_path), "test2.md")
        with open(md_path, "w") as f:
            f.write(f"![Alt]({img_name})")
        try:
            ext = ImageExtractor()
            images = ext.extract_from_markdown(md_path)
            assert images[0].width == 40
            assert images[0].height == 25
        finally:
            os.unlink(md_path)
            os.unlink(img_path)


class TestExtractFromPdf:
    def test_no_images(self):
        import fitz
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((50, 50), "Text only")
        path = tempfile.mktemp(suffix=".pdf")
        pdf.save(path)
        pdf.close()
        try:
            ext = ImageExtractor()
            images = ext.extract_from_pdf(path)
            assert len(images) == 0
        finally:
            os.unlink(path)


class TestLoadImageBytes:
    def test_load_png(self):
        path = _create_temp_image(suffix=".png")
        try:
            ext = ImageExtractor()
            img_bytes, mime, w, h = ext._load_image_bytes(path)
            assert len(img_bytes) > 0
            assert mime == "image/png"
            assert w == 10
            assert h == 10
        finally:
            os.unlink(path)

    def test_load_jpg(self):
        path = _create_temp_image(suffix=".jpg")
        try:
            ext = ImageExtractor()
            img_bytes, mime, w, h = ext._load_image_bytes(path)
            assert mime == "image/jpeg"
        finally:
            os.unlink(path)

    def test_nonexistent_raises(self):
        ext = ImageExtractor()
        try:
            ext._load_image_bytes("/nonexistent/image.png")
            assert False, "Should have raised"
        except FileNotFoundError:
            pass

    def test_dimensions_correct(self):
        path = _create_temp_image(width=100, height=50)
        try:
            ext = ImageExtractor()
            _, _, w, h = ext._load_image_bytes(path)
            assert w == 100
            assert h == 50
        finally:
            os.unlink(path)
