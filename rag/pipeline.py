"""End-to-end RAG orchestration: guardrails -> router -> refiner -> retrieve/graph -> CRAG -> generate."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rag.agent import INJECTION_REFUSAL, CorrectiveRAGAgent
from rag.config import Settings, get_settings
from rag.graph import KnowledgeGraph
from rag.ingest import ingest_path, ingest_texts
from rag.providers.llm import LLM, get_llm
from rag.providers.rerank import Reranker, get_reranker
from rag.refiner import QueryRefiner
from rag.retrieve import HybridRetriever
from rag.router import AdaptiveRouter
from rag.store import VectorStore, get_store
from rag.types import Answer, StrategyType

__all__ = ["RAGPipeline", "INJECTION_REFUSAL"]


class RAGPipeline:
    """Holds the retriever/reranker/LLM/graph so a server can build it once and reuse it."""

    def __init__(
        self,
        store: VectorStore | None = None,
        settings: Settings | None = None,
        llm: LLM | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or get_store(self.settings)
        self.retriever = HybridRetriever(self.store, self.settings)
        self.llm = llm or get_llm(self.settings)
        self.reranker = reranker or get_reranker(self.settings)
        self.graph = KnowledgeGraph(self.settings, llm=self.llm)
        self.refiner = QueryRefiner()
        self.router = AdaptiveRouter()
        self.agent = CorrectiveRAGAgent()

    def _sync_graph(self, use_llm: bool = False) -> None:
        new_chunks = [c for c in self.store.all_chunks() if c.id not in self.graph.chunk_map]
        if new_chunks:
            self.graph.ingest_chunks(new_chunks, use_llm=use_llm)

    # ---- ingestion ---------------------------------------------------------
    def ingest_path(self, path: str) -> int:
        _, n = ingest_path(path, store=self.store, settings=self.settings)
        self.retriever.refresh()
        self._sync_graph(use_llm=False)
        return n

    def ingest_texts(self, texts: list[str], sources: list[str] | None = None) -> int:
        before = self.store.count()
        ingest_texts(texts, sources, store=self.store, settings=self.settings)
        self.retriever.refresh()
        self._sync_graph(use_llm=False)
        return self.store.count() - before

    def ingest_sample_docs(self, reset_first: bool = True) -> dict[str, Any]:
        sample_dir = Path(self.settings.sample_docs_path)
        if reset_first:
            self.reset()
        if not sample_dir.exists():
            return {
                "ingested_chunks": 0,
                "total_chunks": self.store.count(),
                "graph_nodes": len(self.graph.nodes),
                "graph_edges": len(self.graph.edges),
                "graph_communities": len(self.graph.communities),
                "god_nodes": len(self.graph.god_nodes),
                "warning": f"Sample docs directory not found: {sample_dir}",
            }
        n = self.ingest_path(str(sample_dir))
        return {
            "ingested_chunks": n,
            "total_chunks": self.store.count(),
            "graph_nodes": len(self.graph.nodes),
            "graph_edges": len(self.graph.edges),
            "graph_communities": len(self.graph.communities),
            "god_nodes": len(self.graph.god_nodes),
        }

    def reset(self) -> None:
        self.store = get_store(self.settings)
        self.retriever = HybridRetriever(self.store, self.settings)
        self.graph.clear()

    # ---- query -------------------------------------------------------------
    def answer(
        self,
        query: str,
        strategy: StrategyType = "hybrid",
        use_refiner: bool = True,
        use_graph: bool = True,
        use_crag: bool = True,
    ) -> Answer:
        return self.agent.run(
            query,
            self,
            strategy=strategy,
            use_refiner=use_refiner,
            use_graph=use_graph,
            use_crag=use_crag,
        )
