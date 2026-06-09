"""
Chunking — LlamaIndex Nodes (chunks) are produced here via SentenceSplitter.

Documents are split into TextNode instances that preserve parent metadata.
"""

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode

from app.config import settings


def create_splitter() -> SentenceSplitter:
    """Build SentenceSplitter with env-configurable size and overlap."""
    return SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


def documents_to_nodes(documents: list[Document]) -> list[BaseNode]:
    """
    Convert Documents into Nodes (chunks).

    Node/chunk creation happens in this step — each node carries
    source_file, category, created_at, and page_number metadata.
    """
    splitter = create_splitter()
    nodes = splitter.get_nodes_from_documents(documents, show_progress=True)

    for node in nodes:
        # Ensure required metadata keys exist on every chunk.
        node.metadata.setdefault("source_file", "unknown")
        node.metadata.setdefault("category", "unknown")
        node.metadata.setdefault("created_at", None)
        node.metadata.setdefault("page_number", None)

    return nodes
