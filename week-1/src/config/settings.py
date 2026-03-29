import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM Provider Keys ──────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ── Model Selection ─────────────────────────────────────────
DEFAULT_LLM_PROVIDER = os.getenv("DEFAULT_LLM_PROVIDER", "openai")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")
ANTHROPIC_CHAT_MODEL = os.getenv("ANTHROPIC_CHAT_MODEL", "claude-sonnet-4-20250514")
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4o")

# ── Document Processing ────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "10"))

# ── Storage ─────────────────────────────────────────────────
DOCUMENT_STORE_DIR = os.getenv("DOCUMENT_STORE_DIR", "./data/store")

# ── Vision ──────────────────────────────────────────────────
VISION_MAX_TOKENS = int(os.getenv("VISION_MAX_TOKENS", "300"))
VISION_TEMPERATURE = float(os.getenv("VISION_TEMPERATURE", "0.3"))
