"""JSON file-based document storage."""

from __future__ import annotations

import json
import os

from src.document.models import Document, DocumentChunk


class DocumentStore:
    """Persist documents and chunks as JSON files."""

    def __init__(self, store_dir: str = ""):
        from src.config.settings import DOCUMENT_STORE_DIR
        self.store_dir = store_dir or DOCUMENT_STORE_DIR
        os.makedirs(self.store_dir, exist_ok=True)
        os.makedirs(os.path.join(self.store_dir, "chunks"), exist_ok=True)

    def save(self, document: Document) -> str:
        """Save a document to disk."""
        path = os.path.join(self.store_dir, f"{document.doc_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(document.to_dict(), f, indent=2)
        return document.doc_id

    def load(self, doc_id: str) -> Document:
        """Load a document by ID."""
        path = os.path.join(self.store_dir, f"{doc_id}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Document not found: {doc_id}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return Document.from_dict(data)

    def list_documents(self) -> list[dict]:
        """List all stored documents (metadata only)."""
        docs = []
        for fname in os.listdir(self.store_dir):
            if fname.endswith(".json") and not os.path.isdir(
                os.path.join(self.store_dir, fname)
            ):
                path = os.path.join(self.store_dir, fname)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    docs.append({
                        "doc_id": data["doc_id"],
                        "filename": data.get("filename", ""),
                        "doc_type": data.get("doc_type", ""),
                        "created_at": data.get("created_at", ""),
                    })
                except (json.JSONDecodeError, KeyError):
                    continue
        return docs

    def delete(self, doc_id: str) -> bool:
        """Delete a document and its chunks."""
        path = os.path.join(self.store_dir, f"{doc_id}.json")
        chunks_path = os.path.join(self.store_dir, "chunks", f"{doc_id}.json")
        deleted = False
        if os.path.exists(path):
            os.remove(path)
            deleted = True
        if os.path.exists(chunks_path):
            os.remove(chunks_path)
        return deleted

    def save_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Save chunks for a document."""
        if not chunks:
            return
        doc_id = chunks[0].doc_id
        path = os.path.join(self.store_dir, "chunks", f"{doc_id}.json")
        data = [c.to_dict() for c in chunks]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_chunks(self, doc_id: str) -> list[DocumentChunk]:
        """Load chunks for a document."""
        path = os.path.join(self.store_dir, "chunks", f"{doc_id}.json")
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [DocumentChunk.from_dict(c) for c in data]
