"""
Embeddings — Ollama embedding vectors are created through this module.

Used during indexing (chunk → vector) and retrieval (query → vector).
"""

from llama_index.embeddings.ollama import OllamaEmbedding

from app.config import settings


def get_embedding_model() -> OllamaEmbedding:
    """Return the configured Ollama embedding model (default: nomic-embed-text)."""
    return OllamaEmbedding(
        model_name=settings.ollama_embedding_model,
        base_url=settings.ollama_base_url,
    )
