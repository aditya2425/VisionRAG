"""Response generation for RAG pipeline."""

from __future__ import annotations

import time

from src.config.settings import RAG_TEMPERATURE, RAG_SYSTEM_PROMPT


class ResponseGenerator:
    """Generate responses using LLM with RAG context."""

    def __init__(
        self,
        llm_client=None,
        temperature: float = 0.0,
        system_prompt: str = "",
    ):
        self.llm_client = llm_client
        self.temperature = temperature or RAG_TEMPERATURE
        self.system_prompt = system_prompt or RAG_SYSTEM_PROMPT

    def generate(
        self, query: str, formatted_context: str,
    ) -> tuple[str, float]:
        """Generate a response given query and context.

        Returns (response_text, generation_time_ms).
        """
        if self.llm_client is None:
            return self._fallback_generate(query, formatted_context), 0.0

        messages = self._build_messages(query, formatted_context)
        start = time.time()
        try:
            response = self.llm_client.chat(
                prompt=messages[-1]["content"],
                system=self.system_prompt,
                temperature=self.temperature,
            )
        except Exception as e:
            response = f"Error generating response: {e}"
        elapsed = (time.time() - start) * 1000
        return response, elapsed

    def _build_messages(self, query: str, context: str) -> list[dict]:
        """Construct message list for the LLM."""
        user_content = (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer based on the context above. Cite sources using [Source N] markers."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _fallback_generate(self, query: str, context: str) -> str:
        """Simple fallback when no LLM client is available."""
        if not context.strip():
            return "No relevant context found to answer the question."
        # Extract first source text
        lines = [l for l in context.split("\n") if l.strip()]
        if lines:
            return f"Based on the available context: {lines[0][:200]}..."
        return "Unable to generate a response from the given context."
