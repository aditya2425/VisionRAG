"""Text extraction from various document formats."""

from __future__ import annotations

import re


class TextExtractor:
    """Extract plain text from documents."""

    def extract_from_pdf(self, file_path: str) -> str:
        """Extract all text from a PDF file."""
        try:
            import fitz
        except ImportError:
            raise ImportError("PyMuPDF required for PDF text extraction.")
        doc = fitz.open(file_path)
        parts = []
        for page in doc:
            text = page.get_text().strip()
            if text:
                parts.append(text)
        doc.close()
        return "\n\n".join(parts)

    def extract_from_image(self, image_bytes: bytes) -> str:
        """Extract text from an image using OCR (pytesseract)."""
        if not self.is_ocr_available():
            return ""
        try:
            import pytesseract
            from PIL import Image
            import io
            img = Image.open(io.BytesIO(image_bytes))
            return pytesseract.image_to_string(img).strip()
        except Exception:
            return ""

    def extract_from_markdown(self, file_path: str) -> str:
        """Extract plain text from markdown, stripping syntax."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return self.strip_markdown(content)

    def strip_markdown(self, text: str) -> str:
        """Remove markdown formatting, leaving plain text."""
        # Remove images
        text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'\1', text)
        # Remove links, keep text
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
        # Remove headers
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        # Remove bold/italic
        text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
        text = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', text)
        # Remove code blocks
        text = re.sub(r'```[^`]*```', '', text, flags=re.DOTALL)
        # Remove inline code
        text = re.sub(r'`([^`]+)`', r'\1', text)
        # Remove blockquotes
        text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)
        # Remove horizontal rules
        text = re.sub(r'^[-*_]{3,}$', '', text, flags=re.MULTILINE)
        # Remove list markers
        text = re.sub(r'^\s*[-*+]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
        # Collapse whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def is_ocr_available(self) -> bool:
        """Check if pytesseract/tesseract is available."""
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False
