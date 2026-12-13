"""All tunable settings in one place."""
import os
from dataclasses import dataclass
from pathlib import Path

try:  # read GEMINI_API_KEY etc. from a .env file in the project folder (or any parent)
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ImportError:
    pass


# Dropdown choices per provider. "local" = any OpenAI-compatible server (Ollama, LM Studio, vLLM...)
MODEL_CHOICES = {
    "Gemini":    ["gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.8-flash"],
    "OpenAI ":    ["gpt-4o", "gpt-4o-mini"],
    "Anthropic": ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"],
    "Local":     [],  # filled live from the server, see app.py
}


@dataclass
class Settings:
    data_dir: str = "data"

    # models
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini")   # gemini | openai | anthropic
    llm_model: str = os.getenv("LLM_MODEL", "gemini-3.5-flash")
    llm_base_url: str | None = os.getenv("LLM_BASE_URL")      # for Ollama / LM Studio / vLLM
    llm_native_schema: bool = True                            # set False for small local models
    use_reranker: bool = True
    web_search: bool = False

    # chunking
    chunk_chars: int = 1400
    chunk_overlap: int = 200

    # retrieval
    dense_k: int = 20          # candidates from FAISS
    bm25_k: int = 20           # candidates from BM25
    candidate_k: int = 12      # fused candidates handed to the reranker
    top_k_per_field: int = 4   # chunks finally kept per requested field

    # extraction
    max_workers: int = 2       # papers processed in parallel (keep low for Gemini free-tier limits)

    @property
    def index_dir(self) -> Path:
        return Path(self.data_dir) / "index"

    @property
    def uploads_dir(self) -> Path:
        return Path(self.data_dir) / "uploads"
