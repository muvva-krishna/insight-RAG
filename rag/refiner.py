"""Query refinement: domain-aware rewriting, multi-query expansion, and HyDE."""
from __future__ import annotations

import re

from rag.providers.llm import LLM, OllamaLLM, OpenAILLM, StubLLM, generate_json
from rag.text_utils import content_token_set
from rag.types import RefinementResult

_ACRONYM_EXPANSIONS: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"\bsla\b", re.I), ["SLA", "compliance", "uptime", "commitment", "penalty"]),
    (re.compile(r"\b(?:timeout|504|503)\b", re.I), ["gateway timeout", "latency", "error"]),
    (re.compile(r"\b(?:owner|owners|who to page|on-call|oncall|paged)\b", re.I), ["team", "ownership", "on-call", "PagerDuty"]),
    (re.compile(r"\b(?:blast radius|impact|cascade|cascading)\b", re.I), ["transitive dependency", "downstream", "upstream"]),
    (re.compile(r"\b(?:mitigate|mitigation|fix|runbook)\b", re.I), ["runbook", "remediation", "flag", "failover"]),
    (re.compile(r"\b(?:auth|mtls|tls|cert|certificate|handshake|drop connections)\b", re.I), ["mTLS", "SPIFFE", "certificate", "rotation", "TTL", "cipher"]),
    (re.compile(r"\b(?:eviction|fragmentation|memory)\b", re.I), ["eviction", "activedefrag", "Redis"]),
]

_FILLER_PREFIX = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+|tell me\s+|explain\s+|what is\s+|what are\s+)",
    re.I,
)


class QueryRefiner:
    """Rewrites queries, expands into sub-queries, and optionally generates HyDE passages."""

    def rewrite_query(self, query: str, llm: LLM | None = None) -> tuple[str, list[str]]:
        added_terms: list[str] = []
        q_low = query.lower()
        for pat, terms in _ACRONYM_EXPANSIONS:
            if pat.search(query):
                for t in terms:
                    if t.lower() not in q_low and t not in added_terms:
                        added_terms.append(t)

        cleaned = _FILLER_PREFIX.sub("", query.strip()).strip()
        deterministic_rewrite = f"{cleaned} {' '.join(added_terms[:6])}".strip() if added_terms else cleaned

        if llm is None or isinstance(llm, StubLLM):
            return deterministic_rewrite, added_terms

        system = (
            "You are a search query optimizer for enterprise architecture, incident, and runbook docs. "
            'Return ONLY valid JSON: {"rewritten_query": str, "added_terms": [str]}. '
            "Preserve all exact service names, error codes, incident IDs, and runbook IDs verbatim."
        )
        data = generate_json(
            llm,
            system,
            f"Original query: {query}",
            fallback_fn=lambda: {"rewritten_query": deterministic_rewrite, "added_terms": added_terms},
        )
        rewritten = str(data.get("rewritten_query") or deterministic_rewrite).strip()
        llm_terms = [str(t) for t in data.get("added_terms", []) if isinstance(t, str)]
        merged_terms = list(dict.fromkeys([*llm_terms, *added_terms]))
        return rewritten, merged_terms

    def generate_hyde(self, query: str, llm: LLM | None = None) -> str:
        tokens = sorted(content_token_set(query))
        kw = ", ".join(tokens[:8]) if tokens else query
        extra: list[str] = []
        for pat, terms in _ACRONYM_EXPANSIONS:
            if pat.search(query):
                extra.extend(terms)
        extra_str = " ".join(dict.fromkeys(extra))
        deterministic_hyde = (
            f"Technical documentation note regarding {kw}: {query.strip()} "
            f"Relevant operational details, configuration parameters, {extra_str} "
            f"and service dependencies are documented in the architecture and security specifications."
        ).strip()

        if llm is None or not isinstance(llm, OpenAILLM | OllamaLLM):
            return deterministic_hyde

        system = (
            "Write a concise 2-3 sentence hypothetical technical documentation excerpt that directly "
            "answers the user's question using realistic enterprise SRE/architecture terminology. "
            "Do not say 'I don't know' or mention that it is hypothetical."
        )
        try:
            text = llm.generate(system, f"Question: {query}").strip()
            return text or deterministic_hyde
        except Exception:
            return deterministic_hyde

    def expand_multi_query(
        self, query: str, rewritten: str, llm: LLM | None = None
    ) -> list[str]:
        tokens = [t for t in content_token_set(query) if len(t) > 2]
        keyword_variant = " ".join(tokens[:7]) if tokens else query
        deterministic = list(dict.fromkeys([query.strip(), rewritten.strip(), keyword_variant.strip()]))

        if llm is None or isinstance(llm, StubLLM):
            return deterministic[:3]

        system = (
            "Generate 3 focused search sub-queries for a local document retriever to find all evidence needed. "
            "Never use web search operators like site: or filetype:. "
            'Return ONLY valid JSON: {"sub_queries": [str, str, str]}.'
        )
        data = generate_json(
            llm,
            system,
            f"Question: {query}\nRewritten: {rewritten}",
            fallback_fn=lambda: {"sub_queries": deterministic[:3]},
        )
        subs = [str(s).strip() for s in data.get("sub_queries", []) if str(s).strip()]
        if not subs:
            return deterministic[:3]
        return list(dict.fromkeys([query.strip(), *subs]))[:4]

    def refine(
        self,
        query: str,
        llm: LLM | None = None,
        include_hyde: bool = False,
        enabled: bool = True,
    ) -> RefinementResult:
        if not enabled:
            return RefinementResult(
                original_query=query,
                rewritten_query=query,
                sub_queries=[query.strip()] if query.strip() else [],
                hyde_document="",
                added_terms=[],
                diff_summary="Prompt Refiner disabled (using raw query)",
            )
        rewritten, added_terms = self.rewrite_query(query, llm=llm)
        sub_queries = self.expand_multi_query(query, rewritten, llm=llm)
        hyde_doc = self.generate_hyde(query, llm=llm) if include_hyde else ""
        diff_summary = (
            f"Added {len(added_terms)} domain terms ({', '.join(added_terms[:5])})"
            if added_terms
            else "Preserved exact technical query"
        )
        return RefinementResult(
            original_query=query,
            rewritten_query=rewritten,
            sub_queries=sub_queries,
            hyde_document=hyde_doc,
            added_terms=added_terms,
            diff_summary=diff_summary,
        )
