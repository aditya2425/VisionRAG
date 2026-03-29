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

# ── Embedding ──────────────────────────────────────────────
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "256"))

# ── Retrieval ──────────────────────────────────────────────
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "3"))
TEXT_WEIGHT = float(os.getenv("TEXT_WEIGHT", "0.6"))
IMAGE_WEIGHT = float(os.getenv("IMAGE_WEIGHT", "0.4"))

# ── RAG ────────────────────────────────────────────────────
RAG_MAX_CONTEXT_TOKENS = int(os.getenv("RAG_MAX_CONTEXT_TOKENS", "4000"))
RAG_MAX_IMAGES_IN_CONTEXT = int(os.getenv("RAG_MAX_IMAGES_IN_CONTEXT", "3"))
RAG_TEMPERATURE = float(os.getenv("RAG_TEMPERATURE", "0.7"))
RAG_SYSTEM_PROMPT = os.getenv("RAG_SYSTEM_PROMPT",
    "You are a helpful assistant that answers questions based on the provided context. "
    "Always cite your sources using [Source N] markers. If the context includes images, "
    "reference them in your answer. If you cannot answer from the context, say so."
)

# ── Dashboard ──────────────────────────────────────────────
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8501"))
