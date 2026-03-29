"""VisionRAG Week 1 — Document Processing & Extraction.

Usage:
    python main.py ingest <file_path>        # Ingest a document
    python main.py list                      # List ingested documents
    python main.py inspect <doc_id>          # Inspect document details
    python main.py describe-image <path>     # Describe an image via LLM
"""

import argparse
import sys

from src.config.settings import DOCUMENT_STORE_DIR


def cmd_ingest(args):
    """Ingest a document: load, extract, chunk, store."""
    from src.document.loader import DocumentLoader
    from src.document.chunker import DocumentChunker
    from src.storage.document_store import DocumentStore

    loader = DocumentLoader()
    chunker = DocumentChunker()
    store = DocumentStore()

    print(f"Loading {args.file_path}...")
    doc = loader.load(args.file_path)
    print(f"  Type: {doc.doc_type.value}")
    print(f"  Blocks: {len(doc.content_blocks)}")
    print(f"  Raw text length: {len(doc.raw_text)} chars")

    chunks = chunker.chunk_document(doc)
    print(f"  Chunks: {len(chunks)}")

    store.save(doc)
    store.save_chunks(chunks)
    print(f"  Stored as: {doc.doc_id}")


def cmd_list(args):
    """List all ingested documents."""
    from src.storage.document_store import DocumentStore
    store = DocumentStore()
    docs = store.list_documents()
    if not docs:
        print("No documents ingested yet.")
        return
    for d in docs:
        print(f"  {d['doc_id'][:8]}...  {d['filename']:30s}  {d['doc_type']:10s}  {d['created_at'][:19]}")


def cmd_inspect(args):
    """Inspect a document's details."""
    from src.storage.document_store import DocumentStore
    store = DocumentStore()
    try:
        doc = store.load(args.doc_id)
    except FileNotFoundError:
        print(f"Document not found: {args.doc_id}")
        sys.exit(1)

    print(f"Document: {doc.filename}")
    print(f"  ID: {doc.doc_id}")
    print(f"  Type: {doc.doc_type.value}")
    print(f"  Blocks: {len(doc.content_blocks)}")
    print(f"  Raw text: {len(doc.raw_text)} chars")
    print(f"  Created: {doc.created_at}")

    chunks = store.load_chunks(doc.doc_id)
    print(f"  Chunks: {len(chunks)}")
    for c in chunks[:5]:
        has_img = " [IMG]" if c.image else ""
        preview = c.text[:60].replace("\n", " ") if c.text else "(no text)"
        print(f"    [{c.chunk_index}]{has_img} {preview}...")


def cmd_describe_image(args):
    """Describe an image using the vision LLM."""
    from src.llm.client import VisionLLMClient
    from src.document.models import ImageData

    with open(args.image_path, "rb") as f:
        image_bytes = f.read()

    import os
    ext = os.path.splitext(args.image_path)[1].lower()
    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
    mime_type = mime_map.get(ext, "image/png")

    client = VisionLLMClient()
    description = client.describe_image(image_bytes, mime_type=mime_type)
    print(f"Description:\n{description}")


def main():
    parser = argparse.ArgumentParser(description="VisionRAG — Document Processing")
    subparsers = parser.add_subparsers(dest="command")

    p_ingest = subparsers.add_parser("ingest", help="Ingest a document")
    p_ingest.add_argument("file_path", help="Path to document")

    subparsers.add_parser("list", help="List ingested documents")

    p_inspect = subparsers.add_parser("inspect", help="Inspect document details")
    p_inspect.add_argument("doc_id", help="Document ID")

    p_describe = subparsers.add_parser("describe-image", help="Describe an image")
    p_describe.add_argument("image_path", help="Path to image")

    args = parser.parse_args()
    commands = {
        "ingest": cmd_ingest,
        "list": cmd_list,
        "inspect": cmd_inspect,
        "describe-image": cmd_describe_image,
    }
    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
