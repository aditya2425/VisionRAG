"""Tests for RAG pipeline configuration."""

import pytest
from src.rag.config import PipelineConfig


class TestPipelineConfigDefaults:
    def test_default_values(self):
        config = PipelineConfig()
        assert config.llm_provider == "openai"
        assert config.llm_model == "gpt-4o"
        assert config.embedding_provider == "openai"
        assert config.embedding_model == "text-embedding-3-small"
        assert config.embedding_dimension == 256
        assert config.chunk_size == 500
        assert config.chunk_overlap == 100
        assert config.retrieval_top_k == 5
        assert config.rerank_top_k == 3
        assert config.text_weight == 0.6
        assert config.image_weight == 0.4
        assert config.max_context_tokens == 4000
        assert config.max_images == 3
        assert config.use_reranking is True
        assert config.temperature == 0.7

    def test_custom_values(self):
        config = PipelineConfig(
            llm_provider="anthropic", llm_model="claude-sonnet-4-20250514",
            chunk_size=1000, retrieval_top_k=10,
        )
        assert config.llm_provider == "anthropic"
        assert config.llm_model == "claude-sonnet-4-20250514"
        assert config.chunk_size == 1000
        assert config.retrieval_top_k == 10


class TestPipelineConfigToDict:
    def test_to_dict_keys(self):
        d = PipelineConfig().to_dict()
        expected_keys = {
            "llm_provider", "llm_model", "embedding_provider", "embedding_model",
            "embedding_dimension", "chunk_size", "chunk_overlap", "retrieval_top_k",
            "rerank_top_k", "text_weight", "image_weight", "max_context_tokens",
            "max_images", "use_reranking", "temperature",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_values(self):
        config = PipelineConfig(chunk_size=800)
        d = config.to_dict()
        assert d["chunk_size"] == 800

    def test_roundtrip(self):
        original = PipelineConfig(llm_model="test-model", chunk_size=999)
        d = original.to_dict()
        restored = PipelineConfig.from_dict(d)
        assert restored.llm_model == "test-model"
        assert restored.chunk_size == 999


class TestPipelineConfigFromDict:
    def test_from_dict(self):
        data = {"llm_provider": "anthropic", "temperature": 0.3}
        config = PipelineConfig.from_dict(data)
        assert config.llm_provider == "anthropic"
        assert config.temperature == 0.3
        # Defaults for missing keys
        assert config.chunk_size == 500

    def test_from_dict_ignores_unknown(self):
        data = {"llm_provider": "openai", "unknown_key": "value"}
        config = PipelineConfig.from_dict(data)
        assert config.llm_provider == "openai"

    def test_from_dict_empty(self):
        config = PipelineConfig.from_dict({})
        assert config.llm_provider == "openai"  # all defaults


class TestPipelineConfigFromSettings:
    def test_from_settings_loads(self):
        config = PipelineConfig.from_settings()
        assert isinstance(config, PipelineConfig)
        assert config.llm_provider != ""
        assert config.chunk_size > 0
