from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Paths
    CHROMA_DB_DIR: str = str(
        Path(__file__).resolve().parent.parent / "data" / "chroma_db"
    )
    CHROMA_COLLECTION_NAME: str = "documents"

    # Chunking
    CHUNK_SIZE: int = 500  # characters
    CHUNK_OVERLAP: int = 50  # characters

    # Embedding
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen3.5:2b"

    # Retrieval
    TOP_K: int = 5


settings = Settings()
