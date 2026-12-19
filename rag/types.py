"""Shared data structures used across the RAG pipeline."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

StrategyType = Literal["auto", "unified", "hybrid", "graph", "hyde_hybrid", "agentic_crag"]


class Chunk(BaseModel):
    """A chunk of a source document, embedded and stored in the vector store."""

    id: str
    text: str
    source: str
    chunk_index: int = 0
    metadata: dict = Field(default_factory=dict)


class Scored(BaseModel):
    """A chunk with a retrieval/rerank score attached."""

    chunk: Chunk
    score: float
    # Component scores for transparency / debugging (bm25, dense, rerank, graph).
    components: dict[str, float] = Field(default_factory=dict)


class Citation(BaseModel):
    marker: str          # e.g. "[1]"
    source: str
    chunk_id: str
    snippet: str


class GraphNode(BaseModel):
    id: str
    label: str
    entity_type: str = "Concept"
    description: str = ""
    source_chunks: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    community_id: int = 0
    community_label: str = ""
    cohesion: float = 0.0
    degree: int = 0
    is_god_node: bool = False


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    weight: float = 1.0
    confidence: Literal["EXTRACTED", "INFERRED", "AMBIGUOUS"] = "EXTRACTED"
    confidence_score: float = 1.0
    evidence_chunk_id: str = ""
    source_doc: str = ""


class RefinementResult(BaseModel):
    original_query: str
    rewritten_query: str
    sub_queries: list[str] = Field(default_factory=list)
    hyde_document: str = ""
    added_terms: list[str] = Field(default_factory=list)
    diff_summary: str = ""


class RouteDecision(BaseModel):
    requested_strategy: str
    selected_strategy: str
    confidence: float
    reasoning: str
    signals: dict[str, float | int | str | bool] = Field(default_factory=dict)


class EvidenceGrade(BaseModel):
    chunk_id: str
    source: str
    score: float
    status: Literal["relevant", "ambiguous", "irrelevant"]
    rationale: str


class AgentTraceStep(BaseModel):
    step: str
    title: str
    detail: str
    duration_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


class BridgeEntity(BaseModel):
    id: str
    label: str
    entity_type: str = "Entity"
    documents: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    doc_count: int = 0
    mention_count: int = 0


class DocumentLink(BaseModel):
    doc_a: str
    doc_b: str
    source_a: str = ""
    source_b: str = ""
    pub_a: str = ""
    pub_b: str = ""
    shared_entities: list[str] = Field(default_factory=list)
    summary: str = ""


class CrossDocMap(BaseModel):
    total_docs_in_corpus: int = 0
    linked_docs_count: int = 0
    bridge_entities: list[BridgeEntity] = Field(default_factory=list)
    doc_links: list[DocumentLink] = Field(default_factory=list)
    text_summary: list[str] = Field(default_factory=list)
    diagram_nodes: list[dict[str, Any]] = Field(default_factory=list)
    diagram_edges: list[dict[str, Any]] = Field(default_factory=list)
    mermaid: str = ""


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    timestamp: float = 0.0
    citations: list[Citation] = Field(default_factory=list)
    standalone_query: str = ""
    checkpoint_id: str = ""


class MemoryEpisode(BaseModel):
    id: str
    thread_id: str
    user_query: str
    standalone_query: str
    answer_summary: str
    entities: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    timestamp: float = 0.0
    score: float = 0.0


class CheckpointInfo(BaseModel):
    checkpoint_id: str
    parent_checkpoint_id: str | None = None
    step: int = 0
    node: str = ""
    next_nodes: list[str] = Field(default_factory=list)
    created_at: str = ""
    writes_summary: dict[str, Any] = Field(default_factory=dict)


class Answer(BaseModel):
    query: str
    text: str
    citations: list[Citation] = Field(default_factory=list)
    contexts: list[Scored] = Field(default_factory=list)
    refused: bool = False
    blocked: bool = False          # blocked by a guardrail
    guardrail_flags: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    strategy_used: str = "hybrid"
    route_decision: RouteDecision | None = None
    refinement: RefinementResult | None = None
    evidence_grades: list[EvidenceGrade] = Field(default_factory=list)
    trace: list[AgentTraceStep] = Field(default_factory=list)
    graph_subgraph: dict[str, Any] = Field(default_factory=dict)
    cross_doc_map: CrossDocMap = Field(default_factory=CrossDocMap)
    documents_summary: list[dict[str, Any]] = Field(default_factory=list)
    thread_id: str = ""
    checkpoint_id: str = ""
    standalone_query: str = ""
    memory_recalled: list[MemoryEpisode] = Field(default_factory=list)
    active_entities: list[str] = Field(default_factory=list)
    checkpoint_count: int = 0
