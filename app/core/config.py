"""
Application configuration using Pydantic Settings.
Loads environment variables from .env file with sensible defaults.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    APP_NAME: str = "Python Q&A Assistant"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "An AI-powered RAG system that helps data science learners "
        "get accurate, grounded answers to their Python questions."
    )
    DEBUG: bool = False

    # LLM Provider — Groq
    GROQ_API_KEY: str
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 2048

    # Vector Store — ChromaDB
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "python_qa"

    # Embeddings — Sentence Transformers
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Retrieval
    RETRIEVER_TOP_K: int = 5
    RETRIEVER_FETCH_K: int = 20
    MAX_CONTEXT_LENGTH: int = 4000

    # Data Processing
    DATA_DIR: str = "./data"
    MIN_QUESTION_SCORE: int = 3
    MAX_DOCUMENTS: int = 50000
    CHUNK_SIZE: int = 1500
    CHUNK_OVERLAP: int = 200

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
    }


@lru_cache()
def get_settings() -> Settings:
    """
    Cached settings loader — ensures we only parse env vars once.
    Use dependency injection in FastAPI: Depends(get_settings)
    """
    return Settings()
