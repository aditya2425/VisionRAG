"""Vision-capable LLM client wrapping OpenAI and Anthropic."""

from __future__ import annotations

import base64

from src.config.settings import (
    DEFAULT_LLM_PROVIDER, OPENAI_API_KEY, ANTHROPIC_API_KEY,
    OPENAI_CHAT_MODEL, ANTHROPIC_CHAT_MODEL, OPENAI_VISION_MODEL,
    VISION_MAX_TOKENS, VISION_TEMPERATURE,
)


class VisionLLMClient:
    """LLM client with text and vision capabilities."""

    def __init__(
        self,
        provider: str = "",
        model: str = "",
        vision_model: str = "",
    ):
        self.provider = provider or DEFAULT_LLM_PROVIDER
        if self.provider == "openai":
            self.model = model or OPENAI_CHAT_MODEL
            self.vision_model = vision_model or OPENAI_VISION_MODEL
        else:
            self.model = model or ANTHROPIC_CHAT_MODEL
            self.vision_model = self.model

    def chat(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.7,
    ) -> str:
        """Text-only chat completion."""
        if self.provider == "openai":
            return self._call_openai(prompt, system, temperature)
        return self._call_anthropic(prompt, system, temperature)

    def describe_image(
        self,
        image_bytes: bytes,
        prompt: str = "Describe this image in detail.",
        mime_type: str = "image/png",
    ) -> str:
        """Send an image to the vision model for description."""
        if self.provider == "openai":
            return self._call_openai_vision(image_bytes, prompt, mime_type)
        return self._call_anthropic_vision(image_bytes, prompt, mime_type)

    def _call_openai(self, prompt: str, system: str, temperature: float) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature,
        )
        return resp.choices[0].message.content or ""

    def _call_anthropic(self, prompt: str, system: str, temperature: float) -> str:
        from anthropic import Anthropic
        client = Anthropic(api_key=ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return resp.content[0].text

    def _call_openai_vision(
        self, image_bytes: bytes, prompt: str, mime_type: str,
    ) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{mime_type};base64,{b64}"
        resp = client.chat.completions.create(
            model=self.vision_model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            max_tokens=VISION_MAX_TOKENS,
            temperature=VISION_TEMPERATURE,
        )
        return resp.choices[0].message.content or ""

    def _call_anthropic_vision(
        self, image_bytes: bytes, prompt: str, mime_type: str,
    ) -> str:
        from anthropic import Anthropic
        client = Anthropic(api_key=ANTHROPIC_API_KEY)
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        resp = client.messages.create(
            model=self.vision_model,
            max_tokens=VISION_MAX_TOKENS,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": mime_type, "data": b64,
                    }},
                    {"type": "text", "text": prompt},
                ],
            }],
            temperature=VISION_TEMPERATURE,
        )
        return resp.content[0].text
