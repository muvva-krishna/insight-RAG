"""Central configuration loaded from environment / `.env`.

Every heavy component (embeddings, reranker, LLM) has a lightweight deterministic
backend so the full pipeline runs offline with no model downloads or API keys —
this is what keeps CI green and makes the repo trivially reproducible.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Backends
    embedding_backend: Literal["hash", "sentence-transformers"] = "hash"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    rerank_backend: Literal["lexical", "cross-encoder"] = "lexical"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    llm_backend: Literal["stub", "ollama", "openai"] = "stub"
    llm_model: str = "llama3.1:8b"

    # Providers
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: str | None = None
    openai_model: str = "gpt-6-luna"

    # Vector store: "memory" (numpy, no deps — used by CI) | "chroma" (persistent)
    vector_store: Literal["memory", "chroma"] = "memory"
    chroma_path: str = ".chroma"
    collection_name: str = "insightrag"

    # Retrieval / generation knobs
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieve_k: int = 20
    rerank_top_n: int = 5
    hybrid_alpha: float = 0.5
    min_rerank_score: float = 0.0
    max_context_chars: int = 14000

    # Agentic / GraphRAG knobs
    default_strategy: Literal["auto", "hybrid", "graph", "hyde_hybrid", "agentic_crag"] = "auto"
    graph_path: str = ".chroma/knowledge_graph.json"
    graph_max_hops: int = 2
    graph_top_k_entities: int = 6
    enable_llm_graph: bool = True
    crag_confidence_threshold: float = 0.30
    crag_max_iterations: int = 2
    sample_docs_path: str = "data/sample_docs"

    # LangGraph & Context Memory knobs
    memory_backend: Literal["auto", "memory", "sqlite"] = "auto"
    checkpoint_db_path: str = ".chroma/langgraph_memory.sqlite"
    memory_window_turns: int = 4
    memory_top_k_episodes: int = 3

    # Server defaults
    host: str = "127.0.0.1"
    port: int = 5687

    # Embedding dimensionality for the deterministic "hash" backend
    hash_embedding_dim: int = 256


@lru_cache
def get_settings() -> Settings:
    return Settings()
