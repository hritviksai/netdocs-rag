"""Central configuration loaded from environment variables with safe local defaults."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application settings for netdocs-rag."""

    docs_dir: Path = Path(os.getenv("DOCS_DIR", "data/docs"))
    qdrant_path: str = os.getenv("QDRANT_PATH", "./qdrant_db")
    # If QDRANT_URL is set (e.g. http://localhost:6333), connects to Qdrant server instead of local disk
    qdrant_url: str | None = os.getenv("QDRANT_URL") or None
    collection_name: str = os.getenv("COLLECTION_NAME", "netdocs_hybrid")

    dense_model: str = os.getenv("DENSE_MODEL", "BAAI/bge-small-en-v1.5")
    sparse_model: str = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
    dense_dim: int = int(os.getenv("DENSE_DIM", "384"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))

    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.2")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))

    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))


settings = Settings()
