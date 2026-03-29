"""End-to-end RAG pipeline."""

from __future__ import annotations

from src.retrieval.query_engine import QueryEngine
from src.rag.context_builder import ContextBuilder
from src.rag.generator import ResponseGenerator
from src.rag.models import RAGResponse


class RAGPipeline:
    """Full RAG pipeline: retrieve → build context → generate."""

    def __init__(
        self,
        query_engine: QueryEngine,
        context_builder: ContextBuilder,
        generator: ResponseGenerator,
    ):
        self.query_engine = query_engine
        self.context_builder = context_builder
        self.generator = generator

    def run(
        self,
        query: str,
        top_k: int = 5,
        use_reranking: bool = True,
    ) -> RAGResponse:
        """Run the full RAG pipeline."""
        # Retrieve
        query_result = self.query_engine.query(
            query, top_k=top_k, use_reranking=use_reranking,
        )

        # Build context
        context = self.context_builder.build(query_result)
        formatted = self.context_builder.format_for_prompt(context)
        citations = self.context_builder.extract_citations(context)

        # Generate
        answer, gen_time = self.generator.generate(query, formatted)

        return RAGResponse(
            answer=answer,
            citations=citations,
            context=context,
            query=query,
            generation_time_ms=gen_time,
            retrieval_time_ms=query_result.retrieval_time_ms,
            model=getattr(self.generator, 'llm_client', None) and
                  getattr(self.generator.llm_client, 'model', 'unknown') or 'fallback',
        )
