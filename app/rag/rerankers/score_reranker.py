"""
Reranker — score-based local reranking (no cloud dependency).

Fetches top-K candidates from vector search, then keeps the highest-scored
nodes for LLM context. Designed as a pluggable layer so a dedicated cross-encoder
reranker model can replace this implementation later.
"""

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

from app.config import settings


class ScoreReranker(BaseNodePostprocessor):
    """Sort retrieved nodes by similarity score and keep the top N."""

    def __init__(self, top_n: int | None = None) -> None:
        super().__init__()
        self._top_n = top_n or settings.final_top_k

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        sorted_nodes = sorted(
            nodes,
            key=lambda n: n.score if n.score is not None else 0.0,
            reverse=True,
        )
        return sorted_nodes[: self._top_n]


def build_reranker(top_n: int | None = None) -> ScoreReranker:
    """Factory for the active reranker implementation."""
    return ScoreReranker(top_n=top_n)
