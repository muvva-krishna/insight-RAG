"""LLM generation backends.

`stub`   -- deterministic extractive generator (CI/offline). Parses the numbered
            CONTEXT block from the prompt and returns the most query-relevant
            sentence with its citation marker. No network, no keys.
`ollama` -- local models via the Ollama HTTP API (free).
`openai` -- hosted OpenAI chat models (optional, needs OPENAI_API_KEY).

All backends share one interface: ``generate(system, user) -> str``.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from typing import Any, Protocol

from rag.config import Settings, get_settings
from rag.text_utils import content_token_set as _tokens

logger = logging.getLogger(__name__)

_CTX_LINE = re.compile(r"^\s*\[(\d+)\]\s*(?:\(source:\s*([^)]*)\))?\s*(.*)$")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_QUESTION = re.compile(r"^QUESTION:\s*(.*)$", re.IGNORECASE | re.MULTILINE)

REFUSAL = "I don't have enough information in the provided context to answer that."


class LLM(Protocol):
    def generate(self, system: str, user: str) -> str: ...
    def stream(self, system: str, user: str) -> Iterator[str]: ...


class StubLLM:
    """Extractive, deterministic generator used for offline tests and CI.

    It never invents facts: it selects the highest-overlap sentence from the
    supplied context and cites the passage it came from, mirroring how a faithful
    RAG answer should behave.
    """

    def generate(self, system: str, user: str) -> str:
        qmatch = _QUESTION.search(user)
        query = qmatch.group(1) if qmatch else user
        qtok = _tokens(query)

        passages: list[tuple[int, str, str]] = []
        for line in user.splitlines():
            m = _CTX_LINE.match(line)
            if m and m.group(3).strip():
                passages.append((int(m.group(1)), (m.group(2) or "").strip(), m.group(3).strip()))

        if not passages or not qtok:
            return REFUSAL

        doc_passages = [p for p in passages if p[1] != "knowledge_graph"]
        kg_passages = [p for p in passages if p[1] == "knowledge_graph"]

        def _pick_best(group: list[tuple[int, str, str]]) -> tuple[str, int, float]:
            best_sentence, best_marker, best_score = "", 0, -1.0
            for marker, _src, text in group:
                for sent in _SENT_SPLIT.split(text):
                    score = len(qtok & _tokens(sent))
                    if score > best_score and sent.strip():
                        best_sentence, best_marker, best_score = sent.strip(), marker, score
            return best_sentence, best_marker, best_score

        best_sentence, best_marker, best_score = _pick_best(doc_passages)
        if best_score <= 0 and kg_passages:
            best_sentence, best_marker, best_score = _pick_best(kg_passages)

        if best_score <= 0:
            return REFUSAL
        return f"{best_sentence} [{best_marker}]"

    def stream(self, system: str, user: str) -> Iterator[str]:
        text = self.generate(system, user)
        if not text:
            return
        parts = re.findall(r"\S+\s*|\n+", text)
        yield from parts


class OllamaLLM:
    def __init__(self, model: str, base_url: str) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, system: str, user: str) -> str:
        import httpx

        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
        except Exception as exc:
            logger.warning("OllamaLLM.generate failed (%s); falling back to StubLLM.", exc)
            return StubLLM().generate(system, user)

    def stream(self, system: str, user: str) -> Iterator[str]:
        import httpx

        emitted = False
        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": True,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    delta = data.get("message", {}).get("content", "")
                    if delta:
                        emitted = True
                        yield delta
        except Exception as exc:
            logger.warning("OllamaLLM.stream failed (%s); falling back to StubLLM.", exc)
            if not emitted:
                yield from StubLLM().stream(system, user)


class OpenAILLM:
    def __init__(self, model: str, api_key: str) -> None:
        from openai import OpenAI

        self.model = model
        self._client = OpenAI(api_key=api_key)

    def generate(self, system: str, user: str) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("OpenAILLM.generate failed (%s); falling back to StubLLM.", exc)
            return StubLLM().generate(system, user)

    def stream(self, system: str, user: str) -> Iterator[str]:
        emitted = False
        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                stream=True,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    emitted = True
                    yield delta
        except Exception as exc:
            logger.warning("OpenAILLM.stream failed (%s); falling back to StubLLM.", exc)
            if not emitted:
                yield from StubLLM().stream(system, user)


def get_llm(settings: Settings | None = None) -> LLM:
    settings = settings or get_settings()
    if settings.llm_backend == "ollama":
        return OllamaLLM(settings.llm_model, settings.ollama_base_url)
    if settings.llm_backend == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("LLM_BACKEND=openai but OPENAI_API_KEY is not set")
        return OpenAILLM(settings.openai_model, settings.openai_api_key)
    return StubLLM()


def _extract_json_block(raw: str) -> Any:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start_obj = text.find("{")
        end_obj = text.rfind("}")
        if start_obj != -1 and end_obj > start_obj:
            return json.loads(text[start_obj : end_obj + 1])
        start_arr = text.find("[")
        end_arr = text.rfind("]")
        if start_arr != -1 and end_arr > start_arr:
            return json.loads(text[start_arr : end_arr + 1])
        raise


def generate_json(
    llm: LLM | None,
    system: str,
    user: str,
    fallback_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Call an LLM expecting JSON output, falling back deterministically for StubLLM or errors."""
    if llm is None or isinstance(llm, StubLLM):
        return fallback_fn()
    try:
        raw = llm.generate(system, user)
        parsed = _extract_json_block(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return fallback_fn()
