"""Image extraction from documents."""

from __future__ import annotations

import os
import re

from src.document.models import ImageData


class ImageExtractor:
    """Extract images from various document formats."""

    def extract_from_pdf(self, file_path: str) -> list[ImageData]:
        """Extract embedded images from a PDF file."""
        try:
            import fitz
        except ImportError:
            raise ImportError("PyMuPDF required for PDF image extraction.")

        doc = fitz.open(file_path)
        images: list[ImageData] = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            for img in page.get_images(full=True):
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    ext = base_image["ext"]
                    mime_map = {"png": "image/png", "jpeg": "image/jpeg",
                                "jpg": "image/jpeg", "bmp": "image/bmp"}
                    images.append(ImageData(
                        image_bytes=base_image["image"],
                        mime_type=mime_map.get(ext, f"image/{ext}"),
                        width=base_image.get("width", 0),
                        height=base_image.get("height", 0),
                        source_page=page_num + 1,
                    ))
                except Exception:
                    continue

        doc.close()
        return images

    def extract_from_markdown(self, md_path: str) -> list[ImageData]:
        """Extract referenced images from a markdown file."""
        with open(md_path, "r", encoding="utf-8") as f:
            content = f.read()

        md_dir = os.path.dirname(os.path.abspath(md_path))
        pattern = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
        images: list[ImageData] = []

        for alt_text, img_path in pattern.findall(content):
            abs_path = os.path.join(md_dir, img_path) if not os.path.isabs(img_path) else img_path
            if os.path.exists(abs_path):
                try:
                    img_bytes, mime_type, width, height = self._load_image_bytes(abs_path)
                    images.append(ImageData(
                        image_bytes=img_bytes,
                        mime_type=mime_type,
                        width=width,
                        height=height,
                        caption=alt_text,
                    ))
                except Exception:
                    continue
        return images

    def _load_image_bytes(self, path: str) -> tuple[bytes, str, int, int]:
        """Load image file and return (bytes, mime_type, width, height)."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")

        from PIL import Image
        import io

        with open(path, "rb") as f:
            image_bytes = f.read()

        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size

        ext = os.path.splitext(path)[1].lower()
        mime_map = {
            ".png": "image/png", ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg", ".gif": "image/gif",
            ".bmp": "image/bmp", ".webp": "image/webp",
        }
        return image_bytes, mime_map.get(ext, "image/png"), width, height
