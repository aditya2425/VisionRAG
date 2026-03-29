"""Vision-based image description using LLM APIs."""

from __future__ import annotations

from src.document.models import ImageData


class VisionDescriber:
    """Describe images using a vision-capable LLM."""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def describe(self, image: ImageData, context: str = "") -> str:
        """Generate a text description of an image."""
        if self.llm_client is None:
            return ""
        prompt = self._build_prompt(context)
        return self.llm_client.describe_image(
            image_bytes=image.image_bytes,
            prompt=prompt,
            mime_type=image.mime_type,
        )

    def describe_batch(self, images: list[ImageData], context: str = "") -> list[str]:
        """Describe multiple images."""
        return [self.describe(img, context) for img in images]

    def _build_prompt(self, context: str = "") -> str:
        """Build the description prompt."""
        base = (
            "Describe this image in detail. Include what you see, "
            "any text visible in the image, and the overall layout or structure."
        )
        if context:
            base += f"\n\nContext: This image is from a document about: {context}"
        return base
