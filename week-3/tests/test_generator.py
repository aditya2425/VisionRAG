"""Tests for RAG response generator."""

import pytest
from src.rag.generator import ResponseGenerator


class TestResponseGeneratorFallback:
    """Tests with no LLM client (fallback mode)."""

    def test_fallback_with_context(self):
        gen = ResponseGenerator()
        answer, elapsed = gen.generate("What is X?", "X is a variable used in math.")
        assert "X is a variable" in answer
        assert elapsed == 0.0

    def test_fallback_empty_context(self):
        gen = ResponseGenerator()
        answer, _ = gen.generate("What is X?", "")
        assert "No relevant context" in answer

    def test_fallback_whitespace_context(self):
        gen = ResponseGenerator()
        answer, _ = gen.generate("What is X?", "   \n  ")
        assert "No relevant context" in answer

    def test_fallback_long_context_truncated(self):
        gen = ResponseGenerator()
        long_text = "A" * 500
        answer, _ = gen.generate("query", long_text)
        assert len(answer) < 500  # truncated at 200 + prefix

    def test_fallback_multiline_context(self):
        gen = ResponseGenerator()
        context = "Line one about topic.\nLine two about other."
        answer, _ = gen.generate("query", context)
        assert "Line one" in answer


class TestResponseGeneratorWithClient:
    """Tests with a mock LLM client."""

    def test_generate_with_client(self):
        class MockLLM:
            model = "mock-model"
            def chat(self, prompt, system="", temperature=0.7):
                return f"Mock response to: {prompt[:30]}"

        gen = ResponseGenerator(llm_client=MockLLM(), temperature=0.5)
        answer, elapsed = gen.generate("What is AI?", "AI is artificial intelligence.")
        assert "Mock response" in answer
        assert elapsed > 0  # some time elapsed

    def test_generate_client_error(self):
        class BrokenLLM:
            def chat(self, prompt, system="", temperature=0.7):
                raise RuntimeError("API down")

        gen = ResponseGenerator(llm_client=BrokenLLM())
        answer, elapsed = gen.generate("query", "context")
        assert "Error generating response" in answer
        assert "API down" in answer

    def test_custom_temperature(self):
        gen = ResponseGenerator(temperature=0.2)
        assert gen.temperature == 0.2

    def test_custom_system_prompt(self):
        gen = ResponseGenerator(system_prompt="Be concise.")
        assert gen.system_prompt == "Be concise."


class TestBuildMessages:
    def test_message_structure(self):
        gen = ResponseGenerator(system_prompt="You are helpful.")
        messages = gen._build_messages("What is X?", "X is 42.")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are helpful."
        assert messages[1]["role"] == "user"
        assert "Context:" in messages[1]["content"]
        assert "X is 42." in messages[1]["content"]
        assert "What is X?" in messages[1]["content"]
        assert "Cite sources" in messages[1]["content"]

    def test_message_contains_query(self):
        gen = ResponseGenerator()
        messages = gen._build_messages("How does photosynthesis work?", "Plants use sunlight.")
        assert "photosynthesis" in messages[1]["content"]

    def test_message_contains_context(self):
        gen = ResponseGenerator()
        messages = gen._build_messages("query", "unique_context_string")
        assert "unique_context_string" in messages[1]["content"]
