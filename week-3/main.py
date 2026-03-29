"""VisionRAG Week 3 — RAG Pipeline & Evaluation.

Usage:
    python main.py ask <query>                  # Ask a question using RAG
    python main.py evaluate                     # Run evaluation on test cases
    python main.py report                       # Show evaluation report
    python main.py ingest <file_path>           # Ingest and embed a document
    python main.py list                         # List ingested documents
    python main.py search <query>               # Search across documents
"""

import argparse
import json
import sys

from src.config.settings import DOCUMENT_STORE_DIR


def cmd_ask(args):
    """Ask a question using the RAG pipeline."""
    from src.embedding.embedder import TextEmbedder
    from src.embedding.vector_store import InMemoryVectorStore
    from src.retrieval.text_retriever import TextRetriever
    from src.retrieval.image_retriever import ImageRetriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import Reranker
    from src.retrieval.query_engine import QueryEngine
    from src.rag.context_builder import ContextBuilder
    from src.rag.generator import ResponseGenerator
    from src.rag.pipeline import RAGPipeline

    embedder = TextEmbedder()
    store = InMemoryVectorStore()
    text_ret = TextRetriever(store, embedder)
    image_ret = ImageRetriever(store, embedder)
    hybrid = HybridRetriever(text_ret, image_ret)
    reranker = Reranker()
    engine = QueryEngine(hybrid, reranker)

    context_builder = ContextBuilder()
    generator = ResponseGenerator()
    pipeline = RAGPipeline(engine, context_builder, generator)

    result = pipeline.run(args.query, top_k=args.top_k)
    print(f"Query: {result.query}")
    print(f"Model: {result.model}")
    print(f"Retrieval: {result.retrieval_time_ms:.1f}ms | Generation: {result.generation_time_ms:.1f}ms")
    print(f"Sources: {len(result.citations)} citations from {len(result.context.source_documents)} docs")
    print(f"\nAnswer:\n{result.answer}")


def cmd_evaluate(args):
    """Run evaluation metrics."""
    from src.evaluation.evaluator import RAGEvaluator

    evaluator = RAGEvaluator()

    # Load test cases if provided
    if args.input:
        with open(args.input) as f:
            test_cases = json.load(f)
        results = evaluator.evaluate_batch(test_cases)
    else:
        results = {"note": "No test cases provided. Use --input <file.json>"}

    report = evaluator.format_report(results)
    print(report)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output}")


def cmd_ingest(args):
    """Ingest a document: load, chunk, embed, store."""
    from src.document.loader import DocumentLoader
    from src.document.chunker import DocumentChunker
    from src.storage.document_store import DocumentStore
    from src.embedding.embedder import TextEmbedder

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
    parser = argparse.ArgumentParser(description="VisionRAG — RAG Pipeline & Evaluation")
    subparsers = parser.add_subparsers(dest="command")

    p_ask = subparsers.add_parser("ask", help="Ask a question using RAG")
    p_ask.add_argument("query")
    p_ask.add_argument("--top-k", type=int, default=5)

    p_eval = subparsers.add_parser("evaluate", help="Run evaluation")
    p_eval.add_argument("--input", help="JSON file with test cases")
    p_eval.add_argument("--output", help="Save results to JSON file")

    p_ingest = subparsers.add_parser("ingest", help="Ingest a document")
    p_ingest.add_argument("file_path")

    subparsers.add_parser("list", help="List documents")

    p_search = subparsers.add_parser("search", help="Search documents")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    commands = {
        "ask": cmd_ask,
        "evaluate": cmd_evaluate,
        "ingest": cmd_ingest,
        "list": cmd_list,
        "search": cmd_search,
    }
    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
