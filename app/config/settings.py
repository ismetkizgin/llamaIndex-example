"""Central configuration loaded from environment variables."""

from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    """Application settings for Ollama, Qdrant, and RAG pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Ollama
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        alias="OLLAMA_BASE_URL",
    )
    ollama_llm_model: str = Field(default="llama3.2:3b", alias="OLLAMA_LLM_MODEL")
    ollama_embedding_model: str = Field(
        default="nomic-embed-text",
        alias="OLLAMA_EMBEDDING_MODEL",
    )
    ollama_num_ctx: int = Field(
        default=2048,
        alias="OLLAMA_NUM_CTX",
        description="Context window — lower values use less RAM in Docker",
    )

    # Qdrant
    qdrant_host: str = Field(default="localhost", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT")
    qdrant_collection_name: str = Field(
        default="corporate_rag",
        alias="QDRANT_COLLECTION_NAME",
    )

    # Data
    data_dir: Path = Field(default=Path("./data"), alias="DATA_DIR")

    # Chunking
    chunk_size: int = Field(default=512, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, alias="CHUNK_OVERLAP")

    # Retrieval
    similarity_top_k: int = Field(default=20, alias="SIMILARITY_TOP_K")
    final_top_k: int = Field(default=5, alias="FINAL_TOP_K")


settings = Settings()
