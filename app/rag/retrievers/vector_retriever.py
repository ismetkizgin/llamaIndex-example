"""
Retriever — vector search with optional metadata filtering.

Runs similarity search against Qdrant and returns top-K candidate nodes.
"""

from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters

from app.config import settings


def build_retriever(
    index: VectorStoreIndex,
    category: str | None = None,
    similarity_top_k: int | None = None,
):
    """
    Build a vector retriever with optional category metadata filter.

    Retriever executes here during the query phase.
    """
    filters = None
    if category:
        filters = MetadataFilters(
            filters=[ExactMatchFilter(key="category", value=category)]
        )

    return index.as_retriever(
        similarity_top_k=similarity_top_k or settings.similarity_top_k,
        filters=filters,
    )
