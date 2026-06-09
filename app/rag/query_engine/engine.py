"""
Query engine — assembles retriever, reranker, and Ollama LLM.

LLM context is built from reranked source nodes; the final answer and
source citations are extracted from the query response.
"""

import logging
import time

from llama_index.core import QueryBundle, VectorStoreIndex, get_response_synthesizer
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.schema import NodeWithScore
from llama_index.llms.ollama import Ollama

from app.config import settings
from app.models.schemas import ChatResponse, SourceItem
from app.rag.rerankers import build_reranker
from app.rag.retrievers import build_retriever

logger = logging.getLogger(__name__)


def get_llm() -> Ollama:
    """Local LLM served by Ollama. num_ctx is capped to reduce Docker RAM usage."""
    return Ollama(
        model=settings.ollama_llm_model,
        base_url=settings.ollama_base_url,
        request_timeout=300.0,
        temperature=0.1,
        context_window=settings.ollama_num_ctx,
        additional_kwargs={"num_ctx": settings.ollama_num_ctx},
    )


def build_query_engine(
    index: VectorStoreIndex,
    category: str | None = None,
) -> RetrieverQueryEngine:
    """
    Wire retriever → reranker → LLM into a RetrieverQueryEngine.

    LLM context is composed inside RetrieverQueryEngine from reranked nodes.
    """
    retriever = build_retriever(index, category=category)
    reranker = build_reranker()
    llm = get_llm()

    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        llm=llm,
        node_postprocessors=[reranker],
        response_mode=ResponseMode.COMPACT,
    )


def _extract_sources(nodes: list[NodeWithScore]) -> list[SourceItem]:
    """Map source nodes to API source citations (deduplicated per file+page)."""
    sources: list[SourceItem] = []
    seen: set[str] = set()

    for node_with_score in nodes:
        metadata = node_with_score.metadata or {}
        source_file = metadata.get("source_file", "unknown")
        category = metadata.get("category", "unknown")
        page = metadata.get("page_number")
        score = node_with_score.score

        dedupe_key = f"{category}:{source_file}:{page}"
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        sources.append(
            SourceItem(
                file=source_file,
                category=category,
                page=page,
                score=round(score, 4) if score is not None else None,
            )
        )

    return sources


def run_query(
    index: VectorStoreIndex,
    question: str,
    category: str | None = None,
) -> ChatResponse:
    """
    Execute retrieval → reranking → LLM synthesis in separate stages.

    Source citations are derived from the reranked nodes passed to the LLM.
    """
    total_start = time.perf_counter()

    # --- Retriever: vector search runs here ---
    retrieval_start = time.perf_counter()
    retriever = build_retriever(index, category=category)
    retrieved_nodes = retriever.retrieve(question)
    retrieval_elapsed = time.perf_counter() - retrieval_start
    logger.info(
        "Retrieval completed in %.3fs (%d candidates)",
        retrieval_elapsed,
        len(retrieved_nodes),
    )

    # --- Reranker: score sort and top-N selection ---
    rerank_start = time.perf_counter()
    reranker = build_reranker()
    reranked_nodes = reranker.postprocess_nodes(
        retrieved_nodes,
        query_bundle=QueryBundle(question),
    )
    rerank_elapsed = time.perf_counter() - rerank_start
    logger.info(
        "Reranking completed in %.3fs (%d final nodes)",
        rerank_elapsed,
        len(reranked_nodes),
    )

    # --- LLM: context assembled from reranked nodes, answer generated here ---
    llm_start = time.perf_counter()
    llm = get_llm()
    # SIMPLE_SUMMARIZE: tek LLM çağrısı — Docker'da bellek dostu (COMPACT refine döngüsü kullanır)
    synthesizer = get_response_synthesizer(
        llm=llm,
        response_mode=ResponseMode.SIMPLE_SUMMARIZE,
    )
    response = synthesizer.synthesize(question, nodes=reranked_nodes)
    llm_elapsed = time.perf_counter() - llm_start
    logger.info("LLM response completed in %.3fs", llm_elapsed)

    total_elapsed = time.perf_counter() - total_start
    logger.info("Total response time: %.3fs", total_elapsed)

    return ChatResponse(
        question=question,
        answer=str(response),
        sources=_extract_sources(reranked_nodes),
    )
