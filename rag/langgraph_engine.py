"""Production LangGraph StateGraph orchestration for InsightRAG.

Executes a 9-checkpoint stateful RAG network with:
1. `guardrail_in`         - Prompt-injection screening (short-circuits to finalize if blocked)
2. `load_memory`          - Thread window, rolling summary, active entities & semantic episode recall
3. `contextualize_route`  - Coreference resolution & adaptive strategy routing
4. `refine_query`         - Domain-aware query rewrite, sub-queries & HyDE
5. `retrieve_hop1`        - Per-subquery BM25+Dense + RRF + Graphify KG + diversity cap
6. `grade_evidence`       - Calibrated CRAG grading & Hop-2 trigger decision
7. `corrective_hop2`      - Conditional entity-bridge Hop-2 expansion (skips irrelevant chunks)
8. `synthesize_guard_out` - Pre-LLM refusal gate, grounded citation synthesis (with streaming), PII redaction
9. `finalize`             - CrossDocMap, document cards, memory & episode commit

All state stored in `RAGGraphState` is plain JSON/msgpack-serializable dicts & primitives
so `SqliteSaver` persists and replays checkpoints cleanly.
"""
from __future__ import annotations

import queue
import threading
import time
import uuid
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from guardrails import check_injection, redact_pii
from rag.generate import generate_answer
from rag.graph import humanize_source_title
from rag.providers.llm import REFUSAL
from rag.rerank import rerank
from rag.text_utils import content_token_set
from rag.types import (
    AgentTraceStep,
    Answer,
    CheckpointInfo,
    Citation,
    CrossDocMap,
    EvidenceGrade,
    MemoryEpisode,
    RefinementResult,
    RouteDecision,
    Scored,
    StrategyType,
)

if TYPE_CHECKING:
    from rag.pipeline import RAGPipeline

INJECTION_REFUSAL = (
    "Your request looks like a prompt-injection attempt and was blocked by the input "
    "guardrail. Please rephrase as a normal question about the documents."
)


class RAGGraphState(TypedDict, total=False):
    thread_id: str
    raw_query: str
    standalone_query: str
    was_contextualized: bool
    requested_strategy: StrategyType
    selected_strategy: str
    is_unified: bool
    use_refiner: bool
    use_graph: bool
    use_crag: bool
    blocked: bool
    guardrail_flags: list[str]
    recent_turns: list[dict[str, Any]]
    rolling_summary: str
    active_entities: list[str]
    recalled_episodes: list[dict[str, Any]]
    route_decision: dict[str, Any] | None
    refinement: dict[str, Any] | None
    contexts: list[dict[str, Any]]
    subgraph: dict[str, Any]
    evidence_grades: list[dict[str, Any]]
    confidence: float
    needs_hop2: bool
    trace: list[dict[str, Any]]
    answer_text: str
    citations: list[dict[str, Any]]
    refused: bool
    cross_doc_map: dict[str, Any]
    documents_summary: list[dict[str, Any]]
    started_at: float
    lg_checkpoint_ref: str


def _rrf_merge_scored(
    groups: list[list[Scored]],
    limit: int,
    max_per_source: int = 0,
    rrf_k: int = 40,
) -> list[Scored]:
    """Merge ranked candidate groups using Reciprocal Rank Fusion while preserving max component scores."""
    by_id: dict[str, Scored] = {}
    rrf_scores: dict[str, float] = {}

    for group in groups:
        for rank_idx, sc in enumerate(group, start=1):
            cid = sc.chunk.id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank_idx)
            if cid not in by_id:
                by_id[cid] = Scored(
                    chunk=sc.chunk,
                    score=sc.score,
                    components=dict(sc.components),
                )
            else:
                existing = by_id[cid]
                merged_comp = dict(existing.components)
                for k, v in sc.components.items():
                    merged_comp[k] = max(merged_comp.get(k, 0.0), float(v))
                by_id[cid] = Scored(
                    chunk=existing.chunk,
                    score=max(existing.score, sc.score),
                    components=merged_comp,
                )

    if not by_id:
        return []

    max_rrf = max(rrf_scores.values()) or 1.0
    enriched: list[Scored] = []
    for cid, sc in by_id.items():
        rrf_norm = rrf_scores[cid] / max_rrf
        comp = dict(sc.components)
        comp["rrf"] = round(rrf_norm, 4)
        # Blend raw best relevance score with normalized RRF consensus
        blended = round(0.70 * float(sc.score) + 0.30 * rrf_norm, 4)
        enriched.append(Scored(chunk=sc.chunk, score=blended, components=comp))

    ranked = sorted(enriched, key=lambda x: x.score, reverse=True)
    if max_per_source <= 0:
        return ranked[:limit]

    out: list[Scored] = []
    counts: dict[str, int] = {}
    for sc in ranked:
        src = sc.chunk.source
        if counts.get(src, 0) >= max_per_source:
            continue
        out.append(sc)
        counts[src] = counts.get(src, 0) + 1
        if len(out) >= limit:
            break
    return out


def _normalize_components(items: list[Scored]) -> list[Scored]:
    for sc in items:
        comp = sc.components
        comp.setdefault("dense", 0.0)
        comp.setdefault("bm25", 0.0)
        comp.setdefault("graph", 0.0)
        comp.setdefault("rerank", float(sc.score) if sc.chunk.source == "knowledge_graph" else 0.0)
        comp.setdefault("hybrid", max(comp["dense"], comp["bm25"]))
    return items


def _clean_snippet(text: str, max_len: int = 260) -> str:
    import re

    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip()
        and not ln.lstrip().startswith("# ")
        and not re.match(
            r"^[-*]\s*\*\*(?:Source|Author|Published|Category|URL):\*\*",
            ln.strip(),
            re.I,
        )
    ]
    cleaned = " ".join(lines) if lines else text.strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned[: max_len - 3] + "...") if len(cleaned) > max_len else cleaned


def _build_documents_summary(
    contexts: list[Scored],
    citations: list[Citation],
    grades: list[EvidenceGrade],
    pipeline: RAGPipeline,
    bridge_labels: set[str],
) -> list[dict[str, Any]]:
    cited_sources: dict[str, list[str]] = {}
    for c in citations:
        cited_sources.setdefault(c.source, []).append(c.marker)

    grade_by_cid = {g.chunk_id: g.status for g in grades}
    by_source: dict[str, dict[str, Any]] = {}

    for sc in contexts:
        src = sc.chunk.source
        if not src or src == "knowledge_graph":
            continue
        score = round(float(sc.score), 4)
        if src in by_source and score <= by_source[src]["score"]:
            continue
        meta = sc.chunk.metadata or {}
        title = str(meta.get("title") or humanize_source_title(src))
        entities = pipeline.graph._extract_entities_from_text(sc.chunk.text)
        entities_sorted = sorted(
            entities,
            key=lambda e: (0 if e in bridge_labels else 1, e.lower()),
        )[:8]
        snippet = _clean_snippet(sc.chunk.text)
        markers = cited_sources.get(src, [])
        by_source[src] = {
            "source": src,
            "chunk_id": sc.chunk.id,
            "title": title,
            "publication": str(meta.get("publication", "")),
            "published": str(meta.get("published", "")),
            "url": str(meta.get("url", "")),
            "cited": src in cited_sources,
            "citation_markers": markers,
            "marker": markers[0] if markers else "",
            "snippet": snippet,
            "excerpt": snippet,
            "matched_entities": entities_sorted,
            "score": score,
            "grade": grade_by_cid.get(sc.chunk.id, "relevant"),
        }

    docs = list(by_source.values())
    docs.sort(key=lambda d: (not d["cited"], -d["score"]))
    return docs


def grade_contexts(query: str, contexts: list[Scored]) -> tuple[list[EvidenceGrade], float]:
    """Grade retrieved passages against query overlap + retrieval score."""
    q_tokens = content_token_set(query)
    grades: list[EvidenceGrade] = []
    for sc in contexts:
        c_tokens = content_token_set(sc.chunk.text)
        overlap = (len(q_tokens & c_tokens) / max(len(q_tokens), 1)) if q_tokens else 0.0
        base = max(0.0, min(1.0, float(sc.score)))
        combined = round(0.55 * overlap + 0.45 * base, 4)

        if combined >= 0.45:
            status: Literal["relevant", "ambiguous", "irrelevant"] = "relevant"
            rationale = f"Strong lexical/graph alignment ({combined:.2f})."
        elif combined >= 0.20:
            status = "ambiguous"
            rationale = f"Partial evidence overlap ({combined:.2f}); may benefit from hop expansion."
        else:
            status = "irrelevant"
            rationale = f"Low query alignment ({combined:.2f})."

        grades.append(
            EvidenceGrade(
                chunk_id=sc.chunk.id,
                source=sc.chunk.source,
                score=combined,
                status=status,
                rationale=rationale,
            )
        )

    top3 = [g.score for g in grades[:3]]
    confidence = round(sum(top3) / len(top3), 4) if top3 else 0.0
    return grades, confidence


def _format_conversation_context(
    recent_turns: list[dict[str, Any]],
    rolling_summary: str,
    recalled_episodes: list[dict[str, Any]],
) -> str:
    blocks: list[str] = []
    if rolling_summary:
        blocks.append(f"CONVERSATION SUMMARY:\n{rolling_summary}")
    if recent_turns:
        lines = [
            f"- {str(t.get('role', 'user')).upper()}: {str(t.get('content', ''))[:280]}"
            for t in recent_turns[-6:]
        ]
        blocks.append("RECENT CONVERSATION:\n" + "\n".join(lines))
    if recalled_episodes:
        ep_lines = [
            f"- Prior Q: {ep.get('user_query', '')[:120]} | Summary: {ep.get('answer_summary', '')[:180]}"
            for ep in recalled_episodes[:3]
        ]
        blocks.append("RECALLED MEMORY EPISODES:\n" + "\n".join(ep_lines))
    return "\n\n".join(blocks)


class LangGraphRAGEngine:
    """Compiled LangGraph StateGraph executing InsightRAG with durable checkpoints."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline
        self.compiled_graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(RAGGraphState)
        builder.add_node("guardrail_in", self._node_guardrail_in)
        builder.add_node("load_memory", self._node_load_memory)
        builder.add_node("contextualize_route", self._node_contextualize_route)
        builder.add_node("refine_query", self._node_refine_query)
        builder.add_node("retrieve_hop1", self._node_retrieve_hop1)
        builder.add_node("grade_evidence", self._node_grade_evidence)
        builder.add_node("corrective_hop2", self._node_corrective_hop2)
        builder.add_node("synthesize_guard_out", self._node_synthesize_guard_out)
        builder.add_node("finalize", self._node_finalize)

        builder.add_edge(START, "guardrail_in")
        builder.add_conditional_edges(
            "guardrail_in",
            lambda s: "finalize" if s.get("blocked") else "load_memory",
            {"finalize": "finalize", "load_memory": "load_memory"},
        )
        builder.add_edge("load_memory", "contextualize_route")
        builder.add_edge("contextualize_route", "refine_query")
        builder.add_edge("refine_query", "retrieve_hop1")
        builder.add_edge("retrieve_hop1", "grade_evidence")
        builder.add_conditional_edges(
            "grade_evidence",
            lambda s: "corrective_hop2" if s.get("needs_hop2") else "synthesize_guard_out",
            {"corrective_hop2": "corrective_hop2", "synthesize_guard_out": "synthesize_guard_out"},
        )
        builder.add_edge("corrective_hop2", "synthesize_guard_out")
        builder.add_edge("synthesize_guard_out", "finalize")
        builder.add_edge("finalize", END)

        return builder.compile(checkpointer=self.pipeline.memory.checkpointer)

    # ------------------------------------------------------------------
    # Graph Nodes (Checkpoints)
    # ------------------------------------------------------------------
    def _node_guardrail_in(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["raw_query"]
        verdict = check_injection(query)
        step = AgentTraceStep(
            step="guardrail_in",
            title="Input Guardrail Screen",
            detail=(
                f"Blocked prompt injection ({', '.join(verdict.matched)})"
                if verdict.is_injection
                else "Passed prompt-injection check."
            ),
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            data={"blocked": verdict.is_injection, "matched": verdict.matched},
        ).model_dump()
        updates: dict[str, Any] = {
            "blocked": verdict.is_injection,
            "trace": [step],
        }
        if verdict.is_injection:
            updates["guardrail_flags"] = [f"prompt_injection:{m}" for m in verdict.matched]
            updates["answer_text"] = INJECTION_REFUSAL
            updates["citations"] = []
            updates["contexts"] = []
            updates["refused"] = False
        return updates

    def _node_load_memory(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tid = state.get("thread_id", "")
        mem_ctx = self.pipeline.memory.load_context(tid, state["raw_query"]) if tid else {
            "recent_turns": [],
            "rolling_summary": "",
            "active_entities": [],
            "recalled_episodes": [],
        }
        turns_n = len(mem_ctx["recent_turns"]) // 2
        eps_n = len(mem_ctx["recalled_episodes"])
        step = AgentTraceStep(
            step="memory_load",
            title="Context Memory Recall",
            detail=f"Loaded {turns_n} recent turn(s), {len(mem_ctx['active_entities'])} active entities, {eps_n} memory episode(s).",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            data={
                "recent_turns": turns_n,
                "active_entities": mem_ctx["active_entities"][:6],
                "recalled_episodes": eps_n,
            },
        ).model_dump()
        return {
            "recent_turns": mem_ctx["recent_turns"],
            "rolling_summary": mem_ctx["rolling_summary"],
            "active_entities": mem_ctx["active_entities"],
            "recalled_episodes": mem_ctx["recalled_episodes"],
            "trace": [*state.get("trace", []), step],
        }

    def _node_contextualize_route(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_query = state["raw_query"]
        pre_matches = (
            self.pipeline.graph.match_entities(raw_query)
            if self.pipeline.graph.nodes
            else []
        )
        standalone_query, was_ctx = self.pipeline.memory.contextualize_query(
            raw_query=raw_query,
            recent_turns=state.get("recent_turns", []),
            active_entities=state.get("active_entities", []),
            rolling_summary=state.get("rolling_summary", ""),
            llm=self.pipeline.llm,
            entity_match_count=len(pre_matches),
        )
        req_strategy = state.get("requested_strategy", "auto")
        is_unified = req_strategy in ("auto", "unified")
        route_decision = self.pipeline.router.route(
            standalone_query, requested_strategy=req_strategy, graph=self.pipeline.graph
        )
        selected = "unified" if is_unified else route_decision.selected_strategy
        detail = route_decision.reasoning
        if was_ctx:
            detail = f"Contextualized follow-up -> '{standalone_query[:120]}'. {detail}"

        step = AgentTraceStep(
            step="router",
            title=f"Adaptive Router -> {selected}",
            detail=detail,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            data={
                **route_decision.model_dump(),
                "was_contextualized": was_ctx,
                "standalone_query": standalone_query,
            },
        ).model_dump()
        return {
            "standalone_query": standalone_query,
            "was_contextualized": was_ctx,
            "is_unified": is_unified,
            "selected_strategy": selected,
            "route_decision": route_decision.model_dump(),
            "trace": [*state.get("trace", []), step],
        }

    def _node_refine_query(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("standalone_query") or state["raw_query"]
        is_unified = bool(state.get("is_unified", True))
        use_refiner = bool(state.get("use_refiner", True))
        selected = state.get("selected_strategy", "unified")
        route_signals = (state.get("route_decision") or {}).get("signals") or {}

        if is_unified:
            include_hyde = bool(route_signals.get("include_hyde", False))
        else:
            include_hyde = selected in {"hyde_hybrid", "agentic_crag"}

        enabled = use_refiner if is_unified else True
        refinement = self.pipeline.refiner.refine(
            query,
            llm=self.pipeline.llm,
            include_hyde=include_hyde,
            enabled=enabled,
        )
        step = AgentTraceStep(
            step="refiner",
            title="Prompt Refiner -> Retrieval" if enabled else "Prompt Refiner (Bypassed)",
            detail=refinement.diff_summary,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            data={
                "enabled": enabled,
                "rewritten_query": refinement.rewritten_query,
                "sub_queries": refinement.sub_queries,
                "added_terms": refinement.added_terms,
                "has_hyde": bool(refinement.hyde_document),
            },
        ).model_dump()
        return {
            "refinement": refinement.model_dump(),
            "trace": [*state.get("trace", []), step],
        }

    def _node_retrieve_hop1(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("standalone_query") or state["raw_query"]
        is_unified = bool(state.get("is_unified", True))
        use_refiner = bool(state.get("use_refiner", True))
        use_graph = bool(state.get("use_graph", True))
        selected = state.get("selected_strategy", "unified")
        refinement = RefinementResult(**state["refinement"]) if state.get("refinement") else RefinementResult(original_query=query, rewritten_query=query)
        route_signals = (state.get("route_decision") or {}).get("signals") or {}

        subgraph: dict[str, Any] = {
            "nodes": [],
            "edges": [],
            "seed_entities": [],
            "communities_hit": [],
            "god_nodes_hit": [],
        }
        top_n = self.pipeline.settings.rerank_top_n

        if is_unified:
            search_queries: list[str] = []
            if use_refiner:
                candidates_q = [
                    query.strip(),
                    *refinement.sub_queries,
                    refinement.rewritten_query.strip(),
                ]
                if refinement.hyde_document.strip():
                    candidates_q.append(refinement.hyde_document.strip())
                search_queries = list(dict.fromkeys(q for q in candidates_q if q))
            else:
                search_queries = [query.strip()] if query.strip() else []

            sub_reranked_groups: list[list[Scored]] = []
            for sq in search_queries:
                sq_cands = self.pipeline.retriever.retrieve(sq)
                sq_top = rerank(
                    sq, sq_cands, reranker=self.pipeline.reranker, settings=self.pipeline.settings
                )[:3]
                sub_reranked_groups.append(sq_top)

            kg_hits: list[Scored] = []
            if use_graph:
                hops = int(route_signals.get("hops", 2))
                graph_query = (
                    f"{query} {refinement.rewritten_query}".strip()
                    if use_refiner and refinement.rewritten_query != query
                    else query
                )
                kg_hits, subgraph = self.pipeline.graph.retrieve(graph_query, k=top_n, hops=hops)

            kg_summary = [s for s in kg_hits if s.chunk.source == "knowledge_graph"]
            kg_docs = [s for s in kg_hits if s.chunk.source != "knowledge_graph"]
            kg_docs_reranked = (
                rerank(query, kg_docs, reranker=self.pipeline.reranker, settings=self.pipeline.settings)
                if kg_docs
                else []
            )
            merged_cands = _rrf_merge_scored(
                [*sub_reranked_groups, kg_docs_reranked],
                limit=max(self.pipeline.settings.retrieve_k * 2, 30),
            )
            vec_reranked = rerank(
                f"{query} {refinement.rewritten_query}".strip(),
                merged_cands,
                reranker=self.pipeline.reranker,
                settings=self.pipeline.settings,
            )
            contexts = _normalize_components(
                _rrf_merge_scored(
                    [*sub_reranked_groups, vec_reranked, kg_summary],
                    limit=max(top_n + 5, 10),
                    max_per_source=2,
                )
            )
        elif selected == "hybrid":
            cands = self.pipeline.retriever.retrieve(query)
            contexts = _normalize_components(
                rerank(query, cands, reranker=self.pipeline.reranker, settings=self.pipeline.settings)
            )
        elif selected == "graph":
            kg_hits, subgraph = self.pipeline.graph.retrieve(query, k=top_n)
            vec_cands = self.pipeline.retriever.retrieve(refinement.rewritten_query)
            vec_reranked = rerank(
                query, vec_cands, reranker=self.pipeline.reranker, settings=self.pipeline.settings
            )
            contexts = _normalize_components(
                _rrf_merge_scored([kg_hits, vec_reranked], limit=max(top_n + 2, 6))
            )
        elif selected == "hyde_hybrid":
            cands_q = self.pipeline.retriever.retrieve(refinement.rewritten_query)
            cands_hyde = (
                self.pipeline.retriever.retrieve(refinement.hyde_document)
                if refinement.hyde_document
                else []
            )
            merged_cands = _rrf_merge_scored([cands_q, cands_hyde], limit=self.pipeline.settings.retrieve_k)
            contexts = _normalize_components(
                rerank(query, merged_cands, reranker=self.pipeline.reranker, settings=self.pipeline.settings)
            )
        else:  # agentic_crag
            kg_hits, subgraph = self.pipeline.graph.retrieve(query, k=top_n)
            sub_groups = [self.pipeline.retriever.retrieve(sq) for sq in refinement.sub_queries[:3]]
            if refinement.hyde_document:
                sub_groups.append(self.pipeline.retriever.retrieve(refinement.hyde_document))
            merged_cands = _rrf_merge_scored(sub_groups, limit=self.pipeline.settings.retrieve_k)
            vec_reranked = rerank(
                query, merged_cands, reranker=self.pipeline.reranker, settings=self.pipeline.settings
            )
            contexts = _normalize_components(
                _rrf_merge_scored([kg_hits, vec_reranked], limit=max(top_n + 2, 7))
            )

        step = AgentTraceStep(
            step="retrieve_hop_1",
            title=f"Hop-1 Retrieval ({selected})",
            detail=f"Retrieved {len(contexts)} candidate passage(s) via RRF fusion.",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            data={
                "count": len(contexts),
                "graph_nodes": len(subgraph.get("nodes", [])),
                "graph_edges": len(subgraph.get("edges", [])),
            },
        ).model_dump()
        return {
            "contexts": [sc.model_dump() for sc in contexts],
            "subgraph": subgraph,
            "trace": [*state.get("trace", []), step],
        }

    def _node_grade_evidence(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("standalone_query") or state["raw_query"]
        contexts = [Scored(**c) for c in state.get("contexts", [])]
        grades, confidence = grade_contexts(query, contexts)

        is_unified = bool(state.get("is_unified", True))
        use_crag = bool(state.get("use_crag", True))
        selected = state.get("selected_strategy", "unified")
        route_dec = state.get("route_decision") or {}
        route_selected = route_dec.get("selected_strategy", "")
        route_signals = route_dec.get("signals") or {}
        has_signal = any(g.status in ("relevant", "ambiguous") for g in grades) or any(
            float(sc.components.get("rerank", 0.0)) > 0.05 for sc in contexts
        )

        # Calibrated Hop-2 trigger avoids unnecessary drift on off-topic or high-confidence queries
        if is_unified:
            needs_hop2 = bool(
                use_crag
                and has_signal
                and (
                    confidence < max(self.pipeline.settings.crag_confidence_threshold, 0.52)
                    or route_selected == "agentic_crag"
                    or bool(route_signals.get("has_compound_clauses"))
                )
            )
        else:
            needs_hop2 = bool(
                selected == "agentic_crag"
                or (
                    selected != "hybrid"
                    and has_signal
                    and confidence < self.pipeline.settings.crag_confidence_threshold
                )
            )

        relevant_count = sum(1 for g in grades if g.status == "relevant")
        step = AgentTraceStep(
            step="grade",
            title="CRAG Evidence Grader",
            detail=(
                f"Mean top-3 confidence={confidence:.2f} ({relevant_count} relevant); "
                f"hop-2={'scheduled' if needs_hop2 else 'skipped'}."
            ),
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            data={
                "confidence": confidence,
                "relevant": relevant_count,
                "needs_hop2": needs_hop2,
            },
        ).model_dump()
        return {
            "evidence_grades": [g.model_dump() for g in grades],
            "confidence": confidence,
            "needs_hop2": needs_hop2,
            "trace": [*state.get("trace", []), step],
        }

    def _node_corrective_hop2(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("standalone_query") or state["raw_query"]
        is_unified = bool(state.get("is_unified", True))
        use_graph = bool(state.get("use_graph", True))
        selected = state.get("selected_strategy", "unified")
        refinement = RefinementResult(**state["refinement"]) if state.get("refinement") else RefinementResult(original_query=query, rewritten_query=query)
        contexts = [Scored(**c) for c in state.get("contexts", [])]
        grades_map = {
            g["chunk_id"]: g["status"] for g in state.get("evidence_grades", [])
        }
        subgraph = dict(state.get("subgraph") or {})
        top_n = self.pipeline.settings.rerank_top_n

        # Extract bridge entities ONLY from non-irrelevant chunks to prevent query-drift poisoning
        seed_contexts = [
            sc for sc in contexts[:5] if grades_map.get(sc.chunk.id, "relevant") != "irrelevant"
        ]
        if not seed_contexts and selected == "agentic_crag":
            seed_contexts = contexts[:3]

        discovered_entities: list[str] = []
        for sc in seed_contexts:
            for ent in self.pipeline.graph._extract_entities_from_text(sc.chunk.text):
                if ent not in discovered_entities:
                    discovered_entities.append(ent)

        expanded_query = f"{refinement.rewritten_query} {' '.join(discovered_entities[:8])}".strip()
        kg_hop2: list[Scored] = []
        subgraph2: dict[str, Any] = {}
        if not is_unified or use_graph:
            kg_hop2, subgraph2 = self.pipeline.graph.retrieve(expanded_query, k=top_n)
        kg_hop2_docs = [s for s in kg_hop2 if s.chunk.source != "knowledge_graph"]
        kg_hop2_reranked = (
            rerank(
                expanded_query,
                kg_hop2_docs,
                reranker=self.pipeline.reranker,
                settings=self.pipeline.settings,
            )
            if kg_hop2_docs
            else []
        )
        vec_hop2 = rerank(
            expanded_query,
            self.pipeline.retriever.retrieve(expanded_query),
            reranker=self.pipeline.reranker,
            settings=self.pipeline.settings,
        )
        merged_contexts = _normalize_components(
            _rrf_merge_scored(
                [contexts, vec_hop2, kg_hop2_reranked],
                limit=max(top_n + 5, 10),
                max_per_source=2,
            )
        )
        if subgraph2.get("nodes"):
            subgraph = subgraph2

        grades, confidence = grade_contexts(query, merged_contexts)
        step = AgentTraceStep(
            step="corrective_loop",
            title="Corrective Hop-2 Expansion",
            detail=(
                f"Expanded via {len(discovered_entities[:8])} discovered entities; "
                f"post-correction confidence={confidence:.2f}."
            ),
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            data={"discovered_entities": discovered_entities[:8], "confidence": confidence},
        ).model_dump()
        return {
            "contexts": [sc.model_dump() for sc in merged_contexts],
            "subgraph": subgraph,
            "evidence_grades": [g.model_dump() for g in grades],
            "confidence": confidence,
            "trace": [*state.get("trace", []), step],
        }

    def _node_synthesize_guard_out(
        self, state: RAGGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("standalone_query") or state["raw_query"]
        contexts = [Scored(**c) for c in state.get("contexts", [])]
        grades = [EvidenceGrade(**g) for g in state.get("evidence_grades", [])]
        confidence = float(state.get("confidence", 0.0))

        configurable = config.get("configurable") or {}
        token_cb = configurable.get("token_callback")

        # Pre-LLM refusal gate for zero-evidence off-topic queries
        if contexts and all(g.status == "irrelevant" for g in grades) and confidence <= 0.02:
            ans = Answer(query=query, text=REFUSAL, contexts=contexts, refused=True)
        else:
            conv_ctx = _format_conversation_context(
                recent_turns=state.get("recent_turns", []),
                rolling_summary=state.get("rolling_summary", ""),
                recalled_episodes=state.get("recalled_episodes", []),
            )
            ans = generate_answer(
                query,
                contexts,
                llm=self.pipeline.llm,
                settings=self.pipeline.settings,
                conversation_context=conv_ctx,
                token_callback=token_cb,
            )

        gen_step = AgentTraceStep(
            step="generate",
            title="Grounded Citation Synthesis",
            detail=f"Generated answer with {len(ans.citations)} citation(s) (refused={ans.refused}).",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            data={"citations": len(ans.citations), "refused": ans.refused},
        ).model_dump()

        t1 = time.perf_counter()
        redacted, found = redact_pii(ans.text)
        flags = list(state.get("guardrail_flags", []))
        if found:
            ans.text = redacted
            flags.extend(f"pii_redacted:{f}" for f in found)
        pii_step = AgentTraceStep(
            step="guardrail_out",
            title="Output PII Guardrail",
            detail=(
                f"Redacted {len(found)} PII match(es)." if found else "No PII detected in output."
            ),
            duration_ms=round((time.perf_counter() - t1) * 1000, 2),
            data={"redacted_count": len(found)},
        ).model_dump()

        return {
            "answer_text": ans.text,
            "citations": [c.model_dump() for c in ans.citations],
            "refused": ans.refused,
            "guardrail_flags": flags,
            "trace": [*state.get("trace", []), gen_step, pii_step],
        }

    def _node_finalize(self, state: RAGGraphState, config: RunnableConfig) -> dict[str, Any]:
        # Short-circuit cleanly for prompt-injection blocks (keep len(trace) == 1)
        if state.get("blocked"):
            return {
                "cross_doc_map": CrossDocMap().model_dump(),
                "documents_summary": [],
            }

        query = state.get("standalone_query") or state["raw_query"]
        contexts = [Scored(**c) for c in state.get("contexts", [])]
        citations = [Citation(**c) for c in state.get("citations", [])]
        grades = [EvidenceGrade(**g) for g in state.get("evidence_grades", [])]
        answer_text = state.get("answer_text", "")

        cross_doc_map = self.pipeline.graph.build_cross_doc_map(
            query=query,
            contexts=contexts,
            answer_text=answer_text,
        )
        bridge_labels = {be.label for be in cross_doc_map.bridge_entities}
        docs_summary = _build_documents_summary(
            contexts=contexts,
            citations=citations,
            grades=grades,
            pipeline=self.pipeline,
            bridge_labels=bridge_labels,
        )

        # Collect salient entities for multi-turn memory tracking
        tracked_entities: list[str] = []
        subgraph_nodes = (state.get("subgraph") or {}).get("nodes") or []
        for be in cross_doc_map.bridge_entities[:5]:
            if be.label not in tracked_entities:
                tracked_entities.append(be.label)
        for nid, _ in self.pipeline.graph.match_entities(query, top_k=5):
            label = self.pipeline.graph.nodes[nid].label if nid in self.pipeline.graph.nodes else nid
            if label not in tracked_entities:
                tracked_entities.append(label)
        for n in subgraph_nodes[:4]:
            lbl = n.get("label") if isinstance(n, dict) else ""
            if lbl and lbl not in tracked_entities:
                tracked_entities.append(lbl)

        tid = state.get("thread_id", "")
        active_entities = list(state.get("active_entities", []))
        if tid:
            tmp_ans = Answer(
                query=state["raw_query"],
                text=answer_text,
                citations=citations,
                refused=bool(state.get("refused", False)),
                blocked=False,
            )
            active_entities = self.pipeline.memory.commit_turn(
                thread_id=tid,
                user_query=state["raw_query"],
                standalone_query=query,
                answer=tmp_ans,
                entities=tracked_entities[:8],
                checkpoint_id=state.get("lg_checkpoint_ref", ""),
            )

        return {
            "cross_doc_map": cross_doc_map.model_dump(),
            "documents_summary": docs_summary,
            "active_entities": active_entities,
        }

    # ------------------------------------------------------------------
    # State -> Answer Conversion & Checkpoints
    # ------------------------------------------------------------------
    def _state_to_answer(
        self,
        state: dict[str, Any],
        thread_id: str,
        started_at: float,
    ) -> Answer:
        checkpoints = self.get_thread_checkpoints(thread_id) if thread_id else []
        latest_cp = checkpoints[0].checkpoint_id if checkpoints else ""
        route_dec = (
            RouteDecision(**state["route_decision"])
            if state.get("route_decision")
            else None
        )
        refinement = (
            RefinementResult(**state["refinement"])
            if state.get("refinement")
            else None
        )
        return Answer(
            query=state.get("raw_query", ""),
            text=state.get("answer_text", ""),
            citations=[Citation(**c) for c in state.get("citations", [])],
            contexts=[Scored(**c) for c in state.get("contexts", [])],
            refused=bool(state.get("refused", False)),
            blocked=bool(state.get("blocked", False)),
            guardrail_flags=list(state.get("guardrail_flags", [])),
            latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
            strategy_used=str(state.get("selected_strategy") or state.get("requested_strategy") or "unified"),
            route_decision=route_dec,
            refinement=refinement,
            evidence_grades=[EvidenceGrade(**g) for g in state.get("evidence_grades", [])],
            trace=[AgentTraceStep(**t) for t in state.get("trace", [])],
            graph_subgraph=dict(state.get("subgraph") or {}),
            cross_doc_map=CrossDocMap(**(state.get("cross_doc_map") or {})),
            documents_summary=list(state.get("documents_summary") or []),
            thread_id=thread_id,
            checkpoint_id=latest_cp,
            standalone_query=str(state.get("standalone_query") or state.get("raw_query") or ""),
            memory_recalled=[MemoryEpisode(**ep) for ep in state.get("recalled_episodes", [])],
            active_entities=list(state.get("active_entities", [])),
            checkpoint_count=len(checkpoints),
        )

    def _initial_state(
        self,
        query: str,
        thread_id: str,
        strategy: StrategyType,
        use_refiner: bool,
        use_graph: bool,
        use_crag: bool,
    ) -> RAGGraphState:
        return {
            "thread_id": thread_id,
            "raw_query": query,
            "standalone_query": query,
            "was_contextualized": False,
            "requested_strategy": strategy,
            "selected_strategy": strategy,
            "is_unified": strategy in ("auto", "unified"),
            "use_refiner": use_refiner,
            "use_graph": use_graph,
            "use_crag": use_crag,
            "blocked": False,
            "guardrail_flags": [],
            "recent_turns": [],
            "rolling_summary": "",
            "active_entities": [],
            "recalled_episodes": [],
            "route_decision": None,
            "refinement": None,
            "contexts": [],
            "subgraph": {},
            "evidence_grades": [],
            "confidence": 0.0,
            "needs_hop2": False,
            "trace": [],
            "answer_text": "",
            "citations": [],
            "refused": False,
            "cross_doc_map": {},
            "documents_summary": [],
            "started_at": time.perf_counter(),
        }

    def run(
        self,
        query: str,
        strategy: StrategyType = "auto",
        use_refiner: bool = True,
        use_graph: bool = True,
        use_crag: bool = True,
        thread_id: str | None = None,
    ) -> Answer:
        t_start = time.perf_counter()
        tid = thread_id or f"run-{uuid.uuid4().hex[:10]}"
        init_state = self._initial_state(query, tid, strategy, use_refiner, use_graph, use_crag)
        config: RunnableConfig = {"configurable": {"thread_id": tid}}
        final_state = self.compiled_graph.invoke(init_state, config=config)
        return self._state_to_answer(final_state, thread_id=tid, started_at=t_start)

    def stream(
        self,
        query: str,
        strategy: StrategyType = "auto",
        use_refiner: bool = True,
        use_graph: bool = True,
        use_crag: bool = True,
        thread_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream live LangGraph checkpoints, LLM token deltas, and final Answer."""
        t_start = time.perf_counter()
        tid = thread_id or f"chat-{uuid.uuid4().hex[:10]}"
        yield {"event": "thread", "data": {"thread_id": tid}}

        init_state = self._initial_state(query, tid, strategy, use_refiner, use_graph, use_crag)
        ev_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()

        def _token_cb(delta: str) -> None:
            ev_queue.put({"event": "token", "data": {"delta": delta}})

        def _worker() -> None:
            final_accum: dict[str, Any] = dict(init_state)
            config: RunnableConfig = {
                "configurable": {
                    "thread_id": tid,
                    "token_callback": _token_cb,
                }
            }
            try:
                for update in self.compiled_graph.stream(
                    init_state, config=config, stream_mode="updates"
                ):
                    for node_name, node_out in update.items():
                        if isinstance(node_out, dict):
                            prev_trace = final_accum.get("trace") or []
                            final_accum.update(node_out)
                            new_trace = node_out.get("trace")
                            if isinstance(new_trace, list) and len(new_trace) > len(prev_trace):
                                latest_steps = new_trace[len(prev_trace) :]
                            elif isinstance(new_trace, list) and new_trace and node_name == "guardrail_in":
                                latest_steps = new_trace
                            else:
                                latest_steps = []
                            for st in latest_steps:
                                ev_queue.put(
                                    {
                                        "event": "checkpoint",
                                        "data": {"node": node_name, **st},
                                    }
                                )
                ans = self._state_to_answer(final_accum, thread_id=tid, started_at=t_start)
                ev_queue.put({"event": "complete", "data": ans.model_dump()})
            except Exception as exc:
                ev_queue.put({"event": "error", "data": {"message": str(exc)}})
            finally:
                ev_queue.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        while True:
            item = ev_queue.get()
            if item is None:
                break
            yield item
        thread.join(timeout=2)

    def get_thread_checkpoints(self, thread_id: str, limit: int = 40) -> list[CheckpointInfo]:
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        out: list[CheckpointInfo] = []
        try:
            history = list(self.compiled_graph.get_state_history(config))
        except Exception:
            return []
        for snap in history[:limit]:
            meta = snap.metadata or {}
            writes = meta.get("writes") or {}
            node_name = ""
            writes_summary: dict[str, Any] = {}
            if isinstance(writes, dict) and writes:
                first_key = next(iter(writes.keys()))
                node_name = str(first_key)
                val = writes.get(first_key)
                if isinstance(val, dict):
                    writes_summary = {
                        k: (
                            f"{len(v)} item(s)"
                            if isinstance(v, list)
                            else (str(v)[:80] if not isinstance(v, dict) else "{...}")
                        )
                        for k, v in list(val.items())[:5]
                    }
            elif snap.next:
                node_name = str(snap.next[0])
            else:
                vals = snap.values if isinstance(snap.values, dict) else {}
                tr = vals.get("trace")
                if isinstance(tr, list) and tr and isinstance(tr[-1], dict):
                    node_name = "completed"
                    writes_summary = {"steps": f"{len(tr)} trace step(s)"}
                else:
                    node_name = "completed"
            cfg = (snap.config or {}).get("configurable") or {}
            parent_cfg = (snap.parent_config or {}).get("configurable") or {}
            out.append(
                CheckpointInfo(
                    checkpoint_id=str(cfg.get("checkpoint_id", "")),
                    parent_checkpoint_id=str(parent_cfg["checkpoint_id"]) if parent_cfg.get("checkpoint_id") else None,
                    step=int(meta.get("step", 0) or 0),
                    node=node_name,
                    next_nodes=[str(n) for n in (snap.next or ())],
                    created_at=str(snap.created_at or ""),
                    writes_summary=writes_summary,
                )
            )
        return out
