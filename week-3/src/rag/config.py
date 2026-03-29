"""RAG pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import settings


@dataclass
class PipelineConfig:
    """Configuration for the full RAG pipeline."""
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o"
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 256
    chunk_size: int = 500
    chunk_overlap: int = 100
    retrieval_top_k: int = 5
    rerank_top_k: int = 3
    text_weight: float = 0.6
    image_weight: float = 0.4
    max_context_tokens: int = 4000
    max_images: int = 3
    use_reranking: bool = True
    temperature: float = 0.7

    @classmethod
    def from_settings(cls) -> PipelineConfig:
        """Load config from environment settings."""
        return cls(
            llm_provider=settings.DEFAULT_LLM_PROVIDER,
            llm_model=settings.OPENAI_CHAT_MODEL,
            embedding_provider=settings.EMBEDDING_PROVIDER,
            embedding_model=settings.EMBEDDING_MODEL,
            embedding_dimension=settings.EMBEDDING_DIMENSION,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            retrieval_top_k=settings.RETRIEVAL_TOP_K,
            rerank_top_k=settings.RERANK_TOP_K,
            text_weight=settings.TEXT_WEIGHT,
            image_weight=settings.IMAGE_WEIGHT,
            max_context_tokens=settings.RAG_MAX_CONTEXT_TOKENS,
            max_images=settings.RAG_MAX_IMAGES_IN_CONTEXT,
            temperature=settings.RAG_TEMPERATURE,
        )

    def to_dict(self) -> dict:
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "retrieval_top_k": self.retrieval_top_k,
            "rerank_top_k": self.rerank_top_k,
            "text_weight": self.text_weight,
            "image_weight": self.image_weight,
            "max_context_tokens": self.max_context_tokens,
            "max_images": self.max_images,
            "use_reranking": self.use_reranking,
            "temperature": self.temperature,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PipelineConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
