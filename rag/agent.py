"""Agentic Corrective RAG (CRAG) orchestrator with evidence grading,
iterative corrective hop/refinement loop, trace steps, and grounded synthesis.
"""
from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

from guardrails import check_injection, redact_pii
from rag.generate import generate_answer
from rag.graph import humanize_source_title
from rag.rerank import rerank
from rag.text_utils import content_token_set
from rag.types import (
    AgentTraceStep,
    Answer,
    EvidenceGrade,
    Scored,
    StrategyType,
)

if TYPE_CHECKING:
    from rag.pipeline import RAGPipeline

INJECTION_REFUSAL = (
    "Your request looks like a prompt-injection attempt and was blocked by the input "
    "guardrail. Please rephrase as a normal question about the documents."
)


def _merge_scored(groups: list[list[Scored]], limit: int, max_per_source: int = 0) -> list[Scored]:
    by_id: dict[str, Scored] = {}
    for group in groups:
        for sc in group:
            cid = sc.chunk.id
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
    ranked = sorted(by_id.values(), key=lambda x: x.score, reverse=True)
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
    """Ensure every Scored item exposes all unified signal keys."""
    for sc in items:
        comp = sc.components
        comp.setdefault("dense", 0.0)
        comp.setdefault("bm25", 0.0)
        comp.setdefault("graph", 0.0)
        comp.setdefault("rerank", float(sc.score) if sc.chunk.source == "knowledge_graph" else 0.0)
        comp.setdefault("hybrid", max(comp["dense"], comp["bm25"]))
    return items


def _clean_snippet(text: str, max_len: int = 260) -> str:
    """Strip leading markdown title/metadata bullets for a clean UI excerpt."""
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip()
        and not ln.lstrip().startswith("# ")
        and not re.match(r"^[-*]\s*\*\*(?:Source|Author|Published|Category|URL):\*\*", ln.strip(), re.I)
    ]
    cleaned = " ".join(lines) if lines else text.strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned[: max_len - 3] + "...") if len(cleaned) > max_len else cleaned


def _build_documents_summary(
    contexts: list[Scored],
    citations: list[Any],
    grades: list[EvidenceGrade],
    pipeline: RAGPipeline,
    bridge_labels: set[str],
) -> list[dict[str, Any]]:
    """Build deduplicated, human-readable document cards from retrieved contexts."""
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
        # Prioritize bridge entities first
        entities_sorted = sorted(
            entities,
            key=lambda e: (0 if e in bridge_labels else 1, e.lower()),
        )[:8]
        by_source[src] = {
            "source": src,
            "title": title,
            "publication": str(meta.get("publication", "")),
            "published": str(meta.get("published", "")),
            "url": str(meta.get("url", "")),
            "cited": src in cited_sources,
            "citation_markers": cited_sources.get(src, []),
            "snippet": _clean_snippet(sc.chunk.text),
            "matched_entities": entities_sorted,
            "score": score,
            "grade": grade_by_cid.get(sc.chunk.id, "relevant"),
        }

    docs = list(by_source.values())
    docs.sort(key=lambda d: (not d["cited"], -d["score"]))
    return docs


class CorrectiveRAGAgent:
    """Executes adaptive, graph-aware, and corrective RAG workflows with full trace."""

    def grade_contexts(
        self, query: str, contexts: list[Scored]
    ) -> tuple[list[EvidenceGrade], float]:
        q_tokens = content_token_set(query)
        grades: list[EvidenceGrade] = []
        for sc in contexts:
            c_tokens = content_token_set(sc.chunk.text)
            overlap = (len(q_tokens & c_tokens) / max(len(q_tokens), 1)) if q_tokens else 0.0
            base = max(0.0, min(1.0, float(sc.score)))
            combined = round(0.55 * overlap + 0.45 * base, 4)

            if combined >= 0.45:
                status = "relevant"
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

    def run(
        self,
        query: str,
        pipeline: RAGPipeline,
        strategy: StrategyType = "auto",
        use_refiner: bool = True,
        use_graph: bool = True,
        use_crag: bool = True,
    ) -> Answer:
        t_start = time.perf_counter()
        trace: list[AgentTraceStep] = []
        is_unified = strategy in ("auto", "unified")

        # 1. Input guardrail
        t0 = time.perf_counter()
        verdict = check_injection(query)
        trace.append(
            AgentTraceStep(
                step="guardrail_in",
                title="Input Guardrail Screen",
                detail=(
                    f"Blocked prompt injection ({', '.join(verdict.matched)})"
                    if verdict.is_injection
                    else "Passed prompt-injection check."
                ),
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                data={"blocked": verdict.is_injection, "matched": verdict.matched},
            )
        )
        if verdict.is_injection:
            return Answer(
                query=query,
                text=INJECTION_REFUSAL,
                blocked=True,
                guardrail_flags=[f"prompt_injection:{m}" for m in verdict.matched],
                latency_ms=(time.perf_counter() - t_start) * 1000,
                strategy_used=strategy,
                trace=trace,
            )

        # 2. Adaptive Router / Signal Analysis
        t0 = time.perf_counter()
        route_decision = pipeline.router.route(
            query, requested_strategy=strategy, graph=pipeline.graph
        )
        selected = "unified" if is_unified else route_decision.selected_strategy
        trace.append(
            AgentTraceStep(
                step="router",
                title=f"Adaptive Router -> {selected}",
                detail=route_decision.reasoning,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                data=route_decision.model_dump(),
            )
        )

        # 3. Query Refiner
        t0 = time.perf_counter()
        if is_unified:
            include_hyde = bool(route_decision.signals.get("include_hyde", False))
        else:
            include_hyde = selected in {"hyde_hybrid", "agentic_crag"}
        refinement = pipeline.refiner.refine(
            query,
            llm=pipeline.llm,
            include_hyde=include_hyde,
            enabled=use_refiner if is_unified else True,
        )
        trace.append(
            AgentTraceStep(
                step="refiner",
                title="Prompt Refiner -> Retrieval" if (not is_unified or use_refiner) else "Prompt Refiner (Bypassed)",
                detail=refinement.diff_summary,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                data={
                    "enabled": use_refiner if is_unified else True,
                    "rewritten_query": refinement.rewritten_query,
                    "sub_queries": refinement.sub_queries,
                    "added_terms": refinement.added_terms,
                    "has_hyde": bool(refinement.hyde_document),
                },
            )
        )

        # 4. Hop-1 Retrieval
        t0 = time.perf_counter()
        subgraph: dict[str, Any] = {
            "nodes": [],
            "edges": [],
            "seed_entities": [],
            "communities_hit": [],
            "god_nodes_hit": [],
        }
        top_n = pipeline.settings.rerank_top_n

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

            # Per-subquery reranking guarantees every sub-question gets its top evidence
            sub_reranked_groups: list[list[Scored]] = []
            for sq in search_queries:
                sq_cands = pipeline.retriever.retrieve(sq)
                sq_top = rerank(
                    sq, sq_cands, reranker=pipeline.reranker, settings=pipeline.settings
                )[:3]
                sub_reranked_groups.append(sq_top)

            kg_hits: list[Scored] = []
            if use_graph:
                hops = int(route_decision.signals.get("hops", 2))
                graph_query = (
                    f"{query} {refinement.rewritten_query}".strip()
                    if use_refiner and refinement.rewritten_query != query
                    else query
                )
                kg_hits, subgraph = pipeline.graph.retrieve(graph_query, k=top_n, hops=hops)

            kg_summary = [s for s in kg_hits if s.chunk.source == "knowledge_graph"]
            kg_docs = [s for s in kg_hits if s.chunk.source != "knowledge_graph"]
            # Rerank kg_docs against the query while preserving their graph component score
            kg_docs_reranked = rerank(
                query, kg_docs, reranker=pipeline.reranker, settings=pipeline.settings
            ) if kg_docs else []
            merged_cands = _merge_scored(
                [*sub_reranked_groups, kg_docs_reranked],
                limit=max(pipeline.settings.retrieve_k * 2, 30),
            )
            vec_reranked = rerank(
                f"{query} {refinement.rewritten_query}".strip(),
                merged_cands,
                reranker=pipeline.reranker,
                settings=pipeline.settings,
            )
            contexts = _normalize_components(
                _merge_scored(
                    [*sub_reranked_groups, vec_reranked, kg_summary],
                    limit=max(top_n + 5, 10),
                    max_per_source=2,
                )
            )
        elif selected == "hybrid":
            cands = pipeline.retriever.retrieve(query)
            contexts = _normalize_components(
                rerank(query, cands, reranker=pipeline.reranker, settings=pipeline.settings)
            )
        elif selected == "graph":
            kg_hits, subgraph = pipeline.graph.retrieve(query, k=top_n)
            vec_cands = pipeline.retriever.retrieve(refinement.rewritten_query)
            vec_reranked = rerank(
                query, vec_cands, reranker=pipeline.reranker, settings=pipeline.settings
            )
            contexts = _normalize_components(
                _merge_scored([kg_hits, vec_reranked], limit=max(top_n + 2, 6))
            )
        elif selected == "hyde_hybrid":
            cands_q = pipeline.retriever.retrieve(refinement.rewritten_query)
            cands_hyde = (
                pipeline.retriever.retrieve(refinement.hyde_document)
                if refinement.hyde_document
                else []
            )
            merged_cands = _merge_scored([cands_q, cands_hyde], limit=pipeline.settings.retrieve_k)
            contexts = _normalize_components(
                rerank(query, merged_cands, reranker=pipeline.reranker, settings=pipeline.settings)
            )
        else:  # agentic_crag
            kg_hits, subgraph = pipeline.graph.retrieve(query, k=top_n)
            sub_groups = [pipeline.retriever.retrieve(sq) for sq in refinement.sub_queries[:3]]
            if refinement.hyde_document:
                sub_groups.append(pipeline.retriever.retrieve(refinement.hyde_document))
            merged_cands = _merge_scored(sub_groups, limit=pipeline.settings.retrieve_k)
            vec_reranked = rerank(
                query, merged_cands, reranker=pipeline.reranker, settings=pipeline.settings
            )
            contexts = _normalize_components(
                _merge_scored([kg_hits, vec_reranked], limit=max(top_n + 2, 7))
            )

        trace.append(
            AgentTraceStep(
                step="retrieve_hop_1",
                title=f"Hop-1 Retrieval ({selected})",
                detail=f"Retrieved {len(contexts)} candidate passage(s).",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                data={
                    "count": len(contexts),
                    "graph_nodes": len(subgraph.get("nodes", [])),
                    "graph_edges": len(subgraph.get("edges", [])),
                },
            )
        )

        # 5. Evidence Grading
        t0 = time.perf_counter()
        grades, confidence = self.grade_contexts(query, contexts)
        trace.append(
            AgentTraceStep(
                step="grade",
                title="CRAG Evidence Grader",
                detail=f"Mean top-3 confidence={confidence:.2f} across {len(grades)} chunks.",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                data={"confidence": confidence, "relevant": sum(1 for g in grades if g.status == "relevant")},
            )
        )

        # 6. Corrective Loop (for unified with use_crag, agentic_crag, or low-confidence non-hybrid runs)
        should_correct = (
            (
                is_unified
                and use_crag
                and (
                    confidence < max(pipeline.settings.crag_confidence_threshold, 0.85)
                    or route_decision.selected_strategy == "agentic_crag"
                    or bool(route_decision.signals.get("has_compound_clauses"))
                )
            )
            or (
                not is_unified
                and (
                    selected == "agentic_crag"
                    or (selected != "hybrid" and confidence < pipeline.settings.crag_confidence_threshold)
                )
            )
        )
        if should_correct:
            t0 = time.perf_counter()
            discovered_entities: list[str] = []
            for sc in contexts[:4]:
                for ent in pipeline.graph._extract_entities_from_text(sc.chunk.text):
                    if ent not in discovered_entities:
                        discovered_entities.append(ent)
            expanded_query = f"{refinement.rewritten_query} {' '.join(discovered_entities[:8])}".strip()
            kg_hop2: list[Scored] = []
            subgraph2: dict[str, Any] = {}
            if not is_unified or use_graph:
                kg_hop2, subgraph2 = pipeline.graph.retrieve(expanded_query, k=top_n)
            kg_hop2_docs = [s for s in kg_hop2 if s.chunk.source != "knowledge_graph"]
            kg_hop2_reranked = rerank(
                expanded_query,
                kg_hop2_docs,
                reranker=pipeline.reranker,
                settings=pipeline.settings,
            ) if kg_hop2_docs else []
            vec_hop2 = rerank(
                expanded_query,
                pipeline.retriever.retrieve(expanded_query),
                reranker=pipeline.reranker,
                settings=pipeline.settings,
            )
            contexts = _normalize_components(
                _merge_scored(
                    [contexts, vec_hop2, kg_hop2_reranked],
                    limit=max(top_n + 5, 10),
                    max_per_source=2,
                )
            )
            if subgraph2.get("nodes"):
                subgraph = subgraph2
            grades, confidence = self.grade_contexts(query, contexts)
            trace.append(
                AgentTraceStep(
                    step="corrective_loop",
                    title="Corrective Hop-2 Expansion",
                    detail=(
                        f"Expanded via {len(discovered_entities[:8])} discovered entities; "
                        f"post-correction confidence={confidence:.2f}."
                    ),
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    data={"discovered_entities": discovered_entities[:8], "confidence": confidence},
                )
            )

        # 7. Grounded Generation
        t0 = time.perf_counter()
        ans = generate_answer(query, contexts, llm=pipeline.llm, settings=pipeline.settings)
        trace.append(
            AgentTraceStep(
                step="generate",
                title="Grounded Citation Synthesis",
                detail=f"Generated answer with {len(ans.citations)} citation(s) (refused={ans.refused}).",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                data={"citations": len(ans.citations), "refused": ans.refused},
            )
        )

        # 8. Output Guardrail (PII Redaction)
        t0 = time.perf_counter()
        redacted, found = redact_pii(ans.text)
        if found:
            ans.text = redacted
            ans.guardrail_flags.extend(f"pii_redacted:{f}" for f in found)
        trace.append(
            AgentTraceStep(
                step="guardrail_out",
                title="Output PII Guardrail",
                detail=(
                    f"Redacted {len(found)} PII match(es)."
                    if found
                    else "No PII detected in output."
                ),
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                data={"redacted_count": len(found)},
            )
        )

        ans.strategy_used = selected
        ans.route_decision = route_decision
        ans.refinement = refinement
        ans.evidence_grades = grades
        ans.trace = trace
        ans.graph_subgraph = subgraph
        ans.cross_doc_map = pipeline.graph.build_cross_doc_map(
            query=query,
            contexts=contexts,
            answer_text=ans.text,
        )
        bridge_labels = {be.label for be in ans.cross_doc_map.bridge_entities}
        ans.documents_summary = _build_documents_summary(
            contexts=contexts,
            citations=ans.citations,
            grades=grades,
            pipeline=pipeline,
            bridge_labels=bridge_labels,
        )
        ans.latency_ms = (time.perf_counter() - t_start) * 1000
        return ans
