"""Tests for vision-based image description."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.document.vision_describer import VisionDescriber
from src.document.models import ImageData


class MockLLMClient:
    """Mock LLM client that returns canned responses."""
    def __init__(self):
        self.calls = []

    def describe_image(self, image_bytes, prompt="", mime_type="image/png"):
        self.calls.append({
            "image_bytes": image_bytes,
            "prompt": prompt,
            "mime_type": mime_type,
        })
        return "A test image showing a blue rectangle."


class TestDescribe:
    def test_returns_description(self):
        client = MockLLMClient()
        describer = VisionDescriber(llm_client=client)
        img = ImageData(image_bytes=b"fake")
        result = describer.describe(img)
        assert "blue rectangle" in result

    def test_uses_client(self):
        client = MockLLMClient()
        describer = VisionDescriber(llm_client=client)
        img = ImageData(image_bytes=b"data", mime_type="image/jpeg")
        describer.describe(img)
        assert len(client.calls) == 1
        assert client.calls[0]["mime_type"] == "image/jpeg"

    def test_no_client_returns_empty(self):
        describer = VisionDescriber(llm_client=None)
        img = ImageData(image_bytes=b"data")
        result = describer.describe(img)
        assert result == ""

    def test_returns_string(self):
        client = MockLLMClient()
        describer = VisionDescriber(llm_client=client)
        img = ImageData(image_bytes=b"x")
        result = describer.describe(img)
        assert isinstance(result, str)


class TestDescribeBatch:
    def test_empty_batch(self):
        client = MockLLMClient()
        describer = VisionDescriber(llm_client=client)
        results = describer.describe_batch([])
        assert results == []

    def test_multiple_images(self):
        client = MockLLMClient()
        describer = VisionDescriber(llm_client=client)
        images = [ImageData(image_bytes=b"a"), ImageData(image_bytes=b"b")]
        results = describer.describe_batch(images)
        assert len(results) == 2
        assert len(client.calls) == 2


class TestBuildPrompt:
    def test_no_context(self):
        describer = VisionDescriber()
        prompt = describer._build_prompt()
        assert "Describe" in prompt
        assert "detail" in prompt

    def test_with_context(self):
        describer = VisionDescriber()
        prompt = describer._build_prompt(context="machine learning")
        assert "machine learning" in prompt
        assert "Context" in prompt
