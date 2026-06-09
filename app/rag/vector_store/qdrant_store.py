"""
Vector store — Qdrant persistence and index loading.

Embedding vectors are written to Qdrant during indexing via VectorStoreIndex.
"""

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import BaseNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.config import settings
from app.rag.embeddings import get_embedding_model


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def collection_exists(client: QdrantClient) -> bool:
    collections = client.get_collections().collections
    return any(c.name == settings.qdrant_collection_name for c in collections)


def recreate_collection(client: QdrantClient, vector_size: int = 768) -> None:
    """Drop and recreate the Qdrant collection for a fresh index run."""
    if collection_exists(client):
        client.delete_collection(settings.qdrant_collection_name)

    client.create_collection(
        collection_name=settings.qdrant_collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


def build_vector_store(client: QdrantClient | None = None) -> QdrantVectorStore:
    client = client or get_qdrant_client()
    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
    )


def index_nodes_to_qdrant(nodes: list[BaseNode]) -> VectorStoreIndex:
    """
    Embed nodes with Ollama and persist vectors to Qdrant.

    Embedding generation and Qdrant write both occur inside VectorStoreIndex.
    """
    embed_model = get_embedding_model()
    client = get_qdrant_client()

    # nomic-embed-text produces 768-dimensional vectors.
    recreate_collection(client, vector_size=768)

    vector_store = build_vector_store(client)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    return VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )


def load_index_from_qdrant() -> VectorStoreIndex | None:
    """Load an existing VectorStoreIndex from Qdrant if the collection exists."""
    client = get_qdrant_client()
    if not collection_exists(client):
        return None

    embed_model = get_embedding_model()
    vector_store = build_vector_store(client)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
        embed_model=embed_model,
    )
