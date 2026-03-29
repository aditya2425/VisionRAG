"""VisionRAG Week 2 — Multimodal Retrieval Pipeline.

Usage:
    python main.py ingest <file_path>        # Ingest and embed a document
    python main.py list                      # List ingested documents
    python main.py inspect <doc_id>          # Inspect document details
    python main.py search <query>            # Search across documents
"""

import argparse
import sys

from src.config.settings import DOCUMENT_STORE_DIR


def cmd_ingest(args):
    """Ingest a document: load, chunk, embed, store."""
    from src.document.loader import DocumentLoader
    from src.document.chunker import DocumentChunker
    from src.storage.document_store import DocumentStore
    from src.embedding.embedder import TextEmbedder
    from src.embedding.vector_store import InMemoryVectorStore

    loader = DocumentLoader()
    chunker = DocumentChunker()
    store = DocumentStore()
    embedder = TextEmbedder()

    print(f"Loading {args.file_path}...")
    doc = loader.load(args.file_path)
    print(f"  Type: {doc.doc_type.value}, Blocks: {len(doc.content_blocks)}")

    chunks = chunker.chunk_document(doc)
    print(f"  Chunks: {len(chunks)}")

    vectors = embedder.embed_chunks(chunks)
    print(f"  Embeddings: {len(vectors)}")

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
        print(f"  {d['doc_id'][:8]}...  {d['filename']:30s}  {d['doc_type']:10s}")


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
    print(f"  Blocks: {len(doc.content_blocks)}")
    chunks = store.load_chunks(doc.doc_id)
    print(f"  Chunks: {len(chunks)}")


def cmd_search(args):
    """Search across documents."""
    from src.embedding.embedder import TextEmbedder
    from src.embedding.vector_store import InMemoryVectorStore
    from src.retrieval.text_retriever import TextRetriever
    from src.retrieval.image_retriever import ImageRetriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import Reranker
    from src.retrieval.query_engine import QueryEngine

    embedder = TextEmbedder()
    store = InMemoryVectorStore()
    text_ret = TextRetriever(store, embedder)
    image_ret = ImageRetriever(store, embedder)
    hybrid = HybridRetriever(text_ret, image_ret)
    reranker = Reranker()
    engine = QueryEngine(hybrid, reranker)

    result = engine.query(args.query, top_k=args.top_k)
    print(f"Query: {result.query}")
    print(f"Results: {len(result.results)} (in {result.retrieval_time_ms:.1f}ms)")
    for r in result.results:
        img = " [IMG]" if r.chunk.image else ""
        print(f"  [{r.rank}] score={r.score:.4f}{img} {r.chunk.text[:80]}...")


def main():
    parser = argparse.ArgumentParser(description="VisionRAG — Multimodal Retrieval")
    subparsers = parser.add_subparsers(dest="command")

    p_ingest = subparsers.add_parser("ingest", help="Ingest a document")
    p_ingest.add_argument("file_path")

    subparsers.add_parser("list", help="List documents")

    p_inspect = subparsers.add_parser("inspect", help="Inspect document")
    p_inspect.add_argument("doc_id")

    p_search = subparsers.add_parser("search", help="Search documents")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    commands = {
        "ingest": cmd_ingest,
        "list": cmd_list,
        "inspect": cmd_inspect,
        "search": cmd_search,
    }
    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
