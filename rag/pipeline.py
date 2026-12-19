"""End-to-end RAG orchestration powered by LangGraph, Dual-Tier Memory, and Graphify KG."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rag.agent import INJECTION_REFUSAL, CorrectiveRAGAgent
from rag.config import Settings, get_settings
from rag.graph import KnowledgeGraph
from rag.ingest import ingest_path, ingest_texts
from rag.langgraph_engine import LangGraphRAGEngine
from rag.memory import ConversationMemoryStore
from rag.providers.llm import LLM, get_llm
from rag.providers.rerank import Reranker, get_reranker
from rag.refiner import QueryRefiner
from rag.retrieve import HybridRetriever
from rag.router import AdaptiveRouter
from rag.store import VectorStore, get_store
from rag.types import Answer, StrategyType

__all__ = ["RAGPipeline", "INJECTION_REFUSAL"]


class RAGPipeline:
    """Holds retriever, reranker, LLM, Knowledge Graph, Memory Store, and compiled LangGraph."""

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
        self.memory = ConversationMemoryStore(
            self.settings,
            embedder=getattr(self.store, "embedder", None),
        )
        self.langgraph = LangGraphRAGEngine(self)
        self.agent = CorrectiveRAGAgent()

        # Reload persisted graph & sync any missing chunks when using a persistent vector store
        if self.store.count() > 0:
            gp = Path(self.settings.graph_path)
            if gp.exists():
                try:
                    self.graph.load(gp)
                except Exception:
                    pass
            self._sync_graph(use_llm=False)

    def _sync_graph(self, use_llm: bool = False) -> None:
        new_chunks = [c for c in self.store.all_chunks() if c.id not in self.graph.chunk_map]
        if new_chunks:
            self.graph.ingest_chunks(new_chunks, use_llm=use_llm)
            if self.settings.vector_store == "chroma":
                try:
                    self.graph.save(self.settings.graph_path)
                except Exception:
                    pass

    # ---- ingestion ---------------------------------------------------------
    def ingest_path(self, path: str, source_override: str | None = None) -> int:
        _, n = ingest_path(
            path,
            store=self.store,
            settings=self.settings,
            source_override=source_override,
        )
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
        if hasattr(self.store, "clear"):
            self.store.clear()
        else:
            self.store = get_store(self.settings)
        self.retriever = HybridRetriever(self.store, self.settings)
        self.graph.clear()
        if self.settings.vector_store == "chroma":
            Path(self.settings.graph_path).unlink(missing_ok=True)
        self.memory.clear_all()

    # ---- query -------------------------------------------------------------
    def answer(
        self,
        query: str,
        strategy: StrategyType = "hybrid",
        use_refiner: bool = True,
        use_graph: bool = True,
        use_crag: bool = True,
        thread_id: str | None = None,
    ) -> Answer:
        return self.langgraph.run(
            query,
            strategy=strategy,
            use_refiner=use_refiner,
            use_graph=use_graph,
            use_crag=use_crag,
            thread_id=thread_id,
        )

    def stream_answer(
        self,
        query: str,
        strategy: StrategyType = "auto",
        use_refiner: bool = True,
        use_graph: bool = True,
        use_crag: bool = True,
        thread_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        return self.langgraph.stream(
            query,
            strategy=strategy,
            use_refiner=use_refiner,
            use_graph=use_graph,
            use_crag=use_crag,
            thread_id=thread_id,
        )
