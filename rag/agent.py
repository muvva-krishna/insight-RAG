"""Agentic Corrective RAG (CRAG) facade delegating execution to `LangGraphRAGEngine`."""
from __future__ import annotations

from typing import TYPE_CHECKING

from rag.langgraph_engine import (
    INJECTION_REFUSAL,
    grade_contexts,
)
from rag.types import (
    Answer,
    EvidenceGrade,
    Scored,
    StrategyType,
)

if TYPE_CHECKING:
    from rag.pipeline import RAGPipeline

__all__ = ["CorrectiveRAGAgent", "INJECTION_REFUSAL"]


class CorrectiveRAGAgent:
    """Compatibility wrapper around the compiled LangGraph StateGraph engine."""

    def grade_contexts(
        self, query: str, contexts: list[Scored]
    ) -> tuple[list[EvidenceGrade], float]:
        return grade_contexts(query, contexts)

    def run(
        self,
        query: str,
        pipeline: RAGPipeline,
        strategy: StrategyType = "auto",
        use_refiner: bool = True,
        use_graph: bool = True,
        use_crag: bool = True,
        thread_id: str | None = None,
    ) -> Answer:
        return pipeline.langgraph.run(
            query,
            strategy=strategy,
            use_refiner=use_refiner,
            use_graph=use_graph,
            use_crag=use_crag,
            thread_id=thread_id,
        )
