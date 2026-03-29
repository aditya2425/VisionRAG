"""Document loader — dispatches by file type."""

from __future__ import annotations

import os
import re

from src.document.models import (
    Document, DocumentType, ContentBlock, ContentType, ImageData,
)


class DocumentLoader:
    """Load documents from various file formats."""

    def load(self, file_path: str) -> Document:
        """Load a document, dispatching by file extension."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        doc_type = self._detect_type(file_path)
        loaders = {
            DocumentType.PDF: self.load_pdf,
            DocumentType.IMAGE: self.load_image,
            DocumentType.MARKDOWN: self.load_markdown,
            DocumentType.TEXT: self.load_text,
        }
        return loaders[doc_type](file_path)

    def _detect_type(self, file_path: str) -> DocumentType:
        """Detect document type from file extension."""
        ext = os.path.splitext(file_path)[1].lower()
        mapping = {
            ".pdf": DocumentType.PDF,
            ".png": DocumentType.IMAGE,
            ".jpg": DocumentType.IMAGE,
            ".jpeg": DocumentType.IMAGE,
            ".gif": DocumentType.IMAGE,
            ".bmp": DocumentType.IMAGE,
            ".webp": DocumentType.IMAGE,
            ".md": DocumentType.MARKDOWN,
            ".markdown": DocumentType.MARKDOWN,
            ".txt": DocumentType.TEXT,
            ".text": DocumentType.TEXT,
        }
        if ext not in mapping:
            raise ValueError(f"Unsupported file type: {ext}")
        return mapping[ext]

    def load_text(self, file_path: str) -> Document:
        """Load a plain text file."""
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        block = ContentBlock(
            content_type=ContentType.TEXT,
            text=text,
            block_index=0,
        )
        return Document(
            filename=os.path.basename(file_path),
            doc_type=DocumentType.TEXT,
            content_blocks=[block],
            raw_text=text,
        )

    def load_markdown(self, file_path: str) -> Document:
        """Load a markdown file, extracting text and image references."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        md_dir = os.path.dirname(os.path.abspath(file_path))
        blocks: list[ContentBlock] = []
        block_idx = 0

        # Split on image patterns: ![alt](path)
        image_pattern = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
        parts = image_pattern.split(content)

        # parts alternates: text, alt, path, text, alt, path, ...
        i = 0
        while i < len(parts):
            if i + 2 < len(parts) and (i % 3 == 0 or i == 0):
                # Text before image
                text = parts[i].strip()
                if text:
                    blocks.append(ContentBlock(
                        content_type=ContentType.TEXT,
                        text=text,
                        block_index=block_idx,
                    ))
                    block_idx += 1

                # Image reference
                alt_text = parts[i + 1]
                img_path = parts[i + 2]
                abs_img_path = os.path.join(md_dir, img_path) if not os.path.isabs(img_path) else img_path

                if os.path.exists(abs_img_path):
                    try:
                        image_data = self._load_image_file(abs_img_path)
                        image_data.caption = alt_text
                        blocks.append(ContentBlock(
                            content_type=ContentType.IMAGE,
                            text=alt_text,
                            image=image_data,
                            block_index=block_idx,
                        ))
                        block_idx += 1
                    except Exception:
                        pass
                i += 3
            else:
                text = parts[i].strip()
                if text:
                    blocks.append(ContentBlock(
                        content_type=ContentType.TEXT,
                        text=text,
                        block_index=block_idx,
                    ))
                    block_idx += 1
                i += 1

        # If no blocks created (no images found), treat as plain text
        if not blocks:
            blocks.append(ContentBlock(
                content_type=ContentType.TEXT,
                text=content,
                block_index=0,
            ))

        raw_text = "\n".join(b.text for b in blocks if b.content_type == ContentType.TEXT)
        return Document(
            filename=os.path.basename(file_path),
            doc_type=DocumentType.MARKDOWN,
            content_blocks=blocks,
            raw_text=raw_text,
        )

    def load_image(self, file_path: str) -> Document:
        """Load an image file."""
        image_data = self._load_image_file(file_path)
        block = ContentBlock(
            content_type=ContentType.IMAGE,
            text="",
            image=image_data,
            block_index=0,
        )
        return Document(
            filename=os.path.basename(file_path),
            doc_type=DocumentType.IMAGE,
            content_blocks=[block],
            raw_text="",
        )

    def load_pdf(self, file_path: str) -> Document:
        """Load a PDF file, extracting text and images."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("PyMuPDF (fitz) is required for PDF loading. Install with: pip install PyMuPDF")

        doc = fitz.open(file_path)
        blocks: list[ContentBlock] = []
        all_text_parts: list[str] = []
        block_idx = 0

        for page_num in range(len(doc)):
            page = doc[page_num]

            # Extract text
            text = page.get_text().strip()
            if text:
                blocks.append(ContentBlock(
                    content_type=ContentType.TEXT,
                    text=text,
                    page_number=page_num + 1,
                    block_index=block_idx,
                ))
                block_idx += 1
                all_text_parts.append(text)

            # Extract images
            for img_index, img in enumerate(page.get_images(full=True)):
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    ext = base_image["ext"]
                    mime_map = {"png": "image/png", "jpeg": "image/jpeg",
                                "jpg": "image/jpeg", "bmp": "image/bmp"}
                    mime_type = mime_map.get(ext, f"image/{ext}")

                    image_data = ImageData(
                        image_bytes=image_bytes,
                        mime_type=mime_type,
                        width=base_image.get("width", 0),
                        height=base_image.get("height", 0),
                        source_page=page_num + 1,
                    )
                    blocks.append(ContentBlock(
                        content_type=ContentType.IMAGE,
                        image=image_data,
                        page_number=page_num + 1,
                        block_index=block_idx,
                    ))
                    block_idx += 1
                except Exception:
                    continue

        doc.close()
        return Document(
            filename=os.path.basename(file_path),
            doc_type=DocumentType.PDF,
            content_blocks=blocks,
            raw_text="\n\n".join(all_text_parts),
        )

    def _load_image_file(self, file_path: str) -> ImageData:
        """Load an image file and return ImageData."""
        from PIL import Image
        import io

        with open(file_path, "rb") as f:
            image_bytes = f.read()

        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size

        ext = os.path.splitext(file_path)[1].lower()
        mime_map = {
            ".png": "image/png", ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg", ".gif": "image/gif",
            ".bmp": "image/bmp", ".webp": "image/webp",
        }
        mime_type = mime_map.get(ext, "image/png")

        return ImageData(
            image_bytes=image_bytes,
            mime_type=mime_type,
            width=width,
            height=height,
        )
