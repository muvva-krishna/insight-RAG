"""Grounded answer generation with inline citations and an honest refusal path."""
from __future__ import annotations

import re
from collections.abc import Callable

from rag.config import Settings, get_settings
from rag.providers.llm import LLM, REFUSAL, get_llm
from rag.types import Answer, Citation, Scored

SYSTEM_PROMPT = (
    "You are InsightRAG, a Staff Forward-Deployed Engineering AI assistant that writes "
    "in-depth, comprehensive, chat-grade technical explanations strictly grounded in the provided multi-document context.\n"
    "Rules:\n"
    "1. Use ONLY facts found in the numbered CONTEXT passages. Never invent sources, flags, or names.\n"
    "2. Cite every claim inline with its passage marker, e.g. [1] or [2][3].\n"
    "3. If NONE of the context passages contain information relevant to the question, reply exactly: "
    f'"{REFUSAL}"\n'
    "4. Never give a short 2-3 line summary when rich context is available. Write a thorough, multi-section technical response (at least 250-400 words when multiple passages match) structured with Markdown `###` headings:\n"
    "   - `### Direct Technical Breakdown`: Address every part of the question in detail using bullet points, exact CLI commands, flags, YAML fields, and code snippets from the passages with `[n]` citations.\n"
    "   - `### Cross-Document Architecture & Evidence Trail`: Walk step-by-step through how the retrieved documents ([1], [2], [3]...) connect together—explaining what each document contributes, how entities/configs bridge across files, and how you arrived at the conclusion.\n"
    "5. If any sub-question is not covered in the retrieved passages, still provide the full in-depth breakdown for all supported parts and explicitly note which detail was absent from the context."
)

_MARKER = re.compile(r"\[(\d+)\]")


def build_prompt(query: str, contexts: list[Scored], max_chars: int) -> str:
    lines, used = ["CONTEXT:"], 0
    for i, sc in enumerate(contexts, start=1):
        text = sc.chunk.text.strip().replace("\n", " ")
        if used + len(text) > max_chars:
            text = text[: max(0, max_chars - used)]
        lines.append(f"[{i}] (source: {sc.chunk.source}) {text}")
        used += len(text)
        if used >= max_chars:
            break
    lines.append("")
    lines.append(f"QUESTION: {query}")
    lines.append("ANSWER (with citations):")
    return "\n".join(lines)


def _citations_for(text: str, contexts: list[Scored]) -> list[Citation]:
    cites: list[Citation] = []
    seen: set[int] = set()
    for m in _MARKER.finditer(text):
        n = int(m.group(1))
        if n in seen or not (1 <= n <= len(contexts)):
            continue
        seen.add(n)
        chunk = contexts[n - 1].chunk
        snippet = chunk.text.strip().replace("\n", " ")
        cites.append(
            Citation(
                marker=f"[{n}]",
                source=chunk.source,
                chunk_id=chunk.id,
                snippet=snippet[:240] + ("…" if len(snippet) > 240 else ""),
            )
        )
    return cites


def generate_answer(
    query: str,
    contexts: list[Scored],
    llm: LLM | None = None,
    settings: Settings | None = None,
    conversation_context: str = "",
    token_callback: Callable[[str], None] | None = None,
) -> Answer:
    settings = settings or get_settings()

    # Refuse before spending a token when retrieval is empty or too weak.
    top_score = contexts[0].score if contexts else 0.0
    if not contexts or top_score < settings.min_rerank_score:
        return Answer(query=query, text=REFUSAL, contexts=contexts, refused=True)

    llm = llm or get_llm(settings)
    system = SYSTEM_PROMPT
    if conversation_context.strip():
        system = f"{SYSTEM_PROMPT}\n\n{conversation_context.strip()}"
    prompt = build_prompt(query, contexts, settings.max_context_chars)
    if token_callback is not None and hasattr(llm, "stream"):
        parts: list[str] = []
        for delta in llm.stream(system, prompt):
            if delta:
                parts.append(delta)
                token_callback(delta)
        text = "".join(parts).strip()
    else:
        text = llm.generate(system, prompt).strip()

    refused = text.strip().lower().startswith(REFUSAL[:20].lower())
    citations = [] if refused else _citations_for(text, contexts)
    return Answer(
        query=query,
        text=text,
        citations=citations,
        contexts=contexts,
        refused=refused,
    )
