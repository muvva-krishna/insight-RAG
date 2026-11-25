"""Adaptive query router selecting among hybrid, graph, hyde_hybrid, and agentic_crag."""
from __future__ import annotations

import re

from rag.graph import KnowledgeGraph
from rag.types import RouteDecision, StrategyType

_GRAPH_RELATIONAL = re.compile(
    r"\b(?:impact|blast radius|depend|depends|dependency|upstream|downstream|chain|"
    r"transitively|which team|who owns|connected|cascade|cascading|if\s+.+\s+fails|"
    r"eviction storm|violated|sla|pagerduty)\b",
    re.I,
)
_COMPOUND_OR_CRAG = re.compile(
    r"(?:\band which\b|\band what\b|\btriage\b|\broot cause\b|\bmitigate\b.*\bremediation\b|"
    r"\bstep-by-step\b|\bverify\b)",
    re.I,
)
_HYDE_SYMPTOM = re.compile(
    r"\b(?:intermittently|drop connections|why does|how does|best practice|every hour|"
    r"what causes|symptoms?|conceptually)\b",
    re.I,
)


class AdaptiveRouter:
    """Inspects query structure and KnowledgeGraph entity matches to pick a RAG strategy."""

    def route(
        self,
        query: str,
        requested_strategy: StrategyType = "auto",
        graph: KnowledgeGraph | None = None,
    ) -> RouteDecision:
        if requested_strategy not in ("auto", "unified"):
            return RouteDecision(
                requested_strategy=requested_strategy,
                selected_strategy=requested_strategy,
                confidence=1.0,
                reasoning="Explicitly selected by user.",
                signals={"explicit": True},
            )

        matched_entities = graph.match_entities(query) if graph and graph.nodes else []
        entity_count = len(matched_entities)
        has_relational = bool(_GRAPH_RELATIONAL.search(query))
        clause_count = len([c for c in re.split(r"[?;,]+|\band\b", query) if len(c.strip()) > 12])
        has_compound = bool(_COMPOUND_OR_CRAG.search(query)) or clause_count >= 3
        has_symptom = bool(_HYDE_SYMPTOM.search(query))
        communities_hit = (
            len(
                {
                    graph.nodes[nid].community_id
                    for nid, _ in matched_entities
                    if nid in graph.nodes and graph.nodes[nid].community_id > 0
                }
            )
            if graph
            else 0
        )

        include_hyde = has_symptom or has_compound or entity_count == 0
        graph_boost = 1.25 if (entity_count >= 1 and has_relational) else (1.0 if entity_count >= 1 else 0.75)
        hops = 2 if (entity_count >= 1 or has_relational or has_compound) else 1

        signals: dict[str, float | int | str | bool] = {
            "matched_entities": entity_count,
            "communities_hit": communities_hit,
            "has_relational_keywords": has_relational,
            "has_compound_clauses": has_compound,
            "has_symptom_language": has_symptom,
            "clause_count": clause_count,
            "include_hyde": include_hyde,
            "graph_boost": graph_boost,
            "hops": hops,
        }

        if requested_strategy == "unified":
            return RouteDecision(
                requested_strategy="unified",
                selected_strategy="unified",
                confidence=1.0,
                reasoning=(
                    f"Unified pipeline active ({entity_count} graph entity match(es), "
                    f"{communities_hit} Graphify community hit(s), hops={hops}, include_hyde={include_hyde})."
                ),
                signals={**signals, "explicit": True},
            )

        if entity_count >= 1 and has_relational and not has_compound:
            return RouteDecision(
                requested_strategy="auto",
                selected_strategy="graph",
                confidence=0.88,
                reasoning=(
                    f"Detected {entity_count} graph entity match(es) with relational/blast-radius "
                    "keywords; routing to 2-hop Knowledge Graph traversal."
                ),
                signals=signals,
            )

        if has_compound:
            return RouteDecision(
                requested_strategy="auto",
                selected_strategy="agentic_crag",
                confidence=0.85,
                reasoning=(
                    "Detected multi-clause compound / triage query; routing to Agentic "
                    "Corrective RAG with iterative hop & evidence grading."
                ),
                signals=signals,
            )

        if entity_count == 0 and has_symptom:
            return RouteDecision(
                requested_strategy="auto",
                selected_strategy="hyde_hybrid",
                confidence=0.82,
                reasoning=(
                    "Detected symptom/conceptual query without exact entity IDs; routing to "
                    "HyDE + Hybrid retrieval to bridge vocabulary mismatch."
                ),
                signals=signals,
            )

        return RouteDecision(
            requested_strategy="auto",
            selected_strategy="hybrid",
            confidence=0.80,
            reasoning="Direct factual/specification query; routing to fast Hybrid BM25 + Dense + Rerank.",
            signals=signals,
        )
