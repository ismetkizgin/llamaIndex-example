"""Document indexing pipeline — load, chunk, embed, persist to Qdrant."""

import logging
import time
from dataclasses import dataclass

from llama_index.core import VectorStoreIndex

from app.config import settings
from app.rag.chunking import documents_to_nodes
from app.rag.loaders import discover_files, load_documents
from app.rag.vector_store import index_nodes_to_qdrant

logger = logging.getLogger(__name__)


@dataclass
class IndexResult:
    documents_count: int
    nodes_count: int


def run_indexing(data_dir=None) -> tuple[VectorStoreIndex, IndexResult]:
    """Index all documents under data/ and return the index with stats."""
    target = data_dir or settings.data_dir
    total_start = time.perf_counter()

    load_start = time.perf_counter()
    discovered = discover_files(target)
    documents = load_documents(target)
    logger.info(
        "Document loading completed in %.3fs (%d files)",
        time.perf_counter() - load_start,
        len(discovered),
    )

    if not documents:
        raise ValueError(
            f"No documents found in '{target}'. "
            "Add PDF, DOCX, TXT, or MD files under category subfolders."
        )

    chunk_start = time.perf_counter()
    nodes = documents_to_nodes(documents)
    logger.info(
        "Chunking completed in %.3fs (%d nodes)",
        time.perf_counter() - chunk_start,
        len(nodes),
    )

    embed_start = time.perf_counter()
    index = index_nodes_to_qdrant(nodes)
    logger.info(
        "Embedding + Qdrant write completed in %.3fs",
        time.perf_counter() - embed_start,
    )

    logger.info("Total indexing time: %.3fs", time.perf_counter() - total_start)

    return index, IndexResult(
        documents_count=len(discovered),
        nodes_count=len(nodes),
    )
