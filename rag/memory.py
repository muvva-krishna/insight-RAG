"""Dual-tier context memory & retrieval store backed by SQLite or in-memory state.

Provides:
1. Short-term thread memory: recent message window, rolling summary, and active entities.
2. Long-term episodic memory: embedder-backed hybrid (dense cosine + lexical + entity)
   recall of past grounded Q&A episodes.
3. LangGraph checkpointer factory: `SqliteSaver` (WAL mode) for durable persistence or
   `InMemorySaver` for fast, isolated tests.
4. Coreference & follow-up query contextualization (deterministic offline + LLM-enhanced).
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from rag.config import Settings, get_settings
from rag.providers.embeddings import Embedder, get_embedder
from rag.providers.llm import LLM, OllamaLLM, OpenAILLM, generate_json
from rag.text_utils import content_token_set
from rag.types import Answer, ChatTurn, Citation, MemoryEpisode

_COREF_PRONOUNS = re.compile(
    r"\b(?:it|its|they|them|their|that|this|those|these|the same|both|former|latter)\b",
    re.I,
)
_ELLIPTICAL_PREFIX = re.compile(
    r"^(?:what about|how about|and\s|also\s|why\s|where\s|who owns|which runbook|"
    r"how to mitigate|what happens if|can you explain|tell me more)\b",
    re.I,
)


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


class ConversationMemoryStore:
    """Thread-safe conversation state, episodic memory, and LangGraph checkpointer."""

    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings)
        self._lock = threading.RLock()

        resolved = self.settings.memory_backend
        if resolved == "auto":
            resolved = "sqlite" if self.settings.vector_store == "chroma" else "memory"
        self.backend_name: str = resolved

        # In-memory mirrors / primary storage
        self._threads: dict[str, dict[str, Any]] = {}
        self._episodes: dict[str, dict[str, Any]] = {}
        self._conn: sqlite3.Connection | None = None

        if self.backend_name == "sqlite":
            from langgraph.checkpoint.sqlite import SqliteSaver

            db_path = Path(self.settings.checkpoint_db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._init_sqlite_tables()
            self._cp_conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
            self._cp_conn.execute("PRAGMA journal_mode=WAL;")
            self._cp_conn.execute("PRAGMA busy_timeout=5000;")
            self.checkpointer: Any = SqliteSaver(self._cp_conn)
            self.checkpointer.setup()
        else:
            self.checkpointer = InMemorySaver()

    def _init_sqlite_tables(self) -> None:
        assert self._conn is not None
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_threads (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    rolling_summary TEXT NOT NULL DEFAULT '',
                    active_entities_json TEXT NOT NULL DEFAULT '[]',
                    messages_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_episodes (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    user_query TEXT NOT NULL,
                    standalone_query TEXT NOT NULL,
                    answer_summary TEXT NOT NULL,
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    timestamp REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Thread CRUD
    # ------------------------------------------------------------------
    def create_thread(self, title: str | None = None, thread_id: str | None = None) -> dict[str, Any]:
        now = time.time()
        tid = thread_id or uuid.uuid4().hex[:12]
        with self._lock:
            existing = self._get_thread_raw(tid)
            if existing is not None:
                return self._thread_meta(existing)
            rec = {
                "thread_id": tid,
                "title": (title or "New Conversation").strip()[:80],
                "rolling_summary": "",
                "active_entities": [],
                "messages": [],
                "created_at": now,
                "updated_at": now,
            }
            self._save_thread_raw(rec)
            return self._thread_meta(rec)

    def _get_thread_raw(self, thread_id: str) -> dict[str, Any] | None:
        if self.backend_name == "sqlite" and self._conn is not None:
            cur = self._conn.execute(
                "SELECT thread_id, title, rolling_summary, active_entities_json, messages_json, created_at, updated_at "
                "FROM chat_threads WHERE thread_id = ?",
                (thread_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "thread_id": row[0],
                "title": row[1],
                "rolling_summary": row[2],
                "active_entities": json.loads(row[3] or "[]"),
                "messages": json.loads(row[4] or "[]"),
                "created_at": float(row[5]),
                "updated_at": float(row[6]),
            }
        return self._threads.get(thread_id)

    def _save_thread_raw(self, rec: dict[str, Any]) -> None:
        if self.backend_name == "sqlite" and self._conn is not None:
            self._conn.execute(
                """
                INSERT INTO chat_threads
                    (thread_id, title, rolling_summary, active_entities_json, messages_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    title = excluded.title,
                    rolling_summary = excluded.rolling_summary,
                    active_entities_json = excluded.active_entities_json,
                    messages_json = excluded.messages_json,
                    updated_at = excluded.updated_at
                """,
                (
                    rec["thread_id"],
                    rec["title"],
                    rec["rolling_summary"],
                    json.dumps(rec["active_entities"]),
                    json.dumps(rec["messages"]),
                    rec["created_at"],
                    rec["updated_at"],
                ),
            )
            self._conn.commit()
        else:
            self._threads[rec["thread_id"]] = rec

    def _thread_meta(self, rec: dict[str, Any]) -> dict[str, Any]:
        return {
            "thread_id": rec["thread_id"],
            "title": rec["title"],
            "turn_count": len(rec["messages"]) // 2,
            "message_count": len(rec["messages"]),
            "active_entities": list(rec["active_entities"]),
            "rolling_summary": rec["rolling_summary"],
            "created_at": rec["created_at"],
            "updated_at": rec["updated_at"],
        }

    def list_threads(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.backend_name == "sqlite" and self._conn is not None:
                cur = self._conn.execute(
                    "SELECT thread_id, title, rolling_summary, active_entities_json, messages_json, created_at, updated_at "
                    "FROM chat_threads ORDER BY updated_at DESC"
                )
                rows = cur.fetchall()
                return [
                    self._thread_meta(
                        {
                            "thread_id": r[0],
                            "title": r[1],
                            "rolling_summary": r[2],
                            "active_entities": json.loads(r[3] or "[]"),
                            "messages": json.loads(r[4] or "[]"),
                            "created_at": float(r[5]),
                            "updated_at": float(r[6]),
                        }
                    )
                    for r in rows
                ]
            ordered = sorted(
                self._threads.values(), key=lambda r: r["updated_at"], reverse=True
            )
            return [self._thread_meta(r) for r in ordered]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._get_thread_raw(thread_id)
            if rec is None:
                return None
            episodes = self._episodes_for_thread(thread_id)
            return {
                **self._thread_meta(rec),
                "messages": list(rec["messages"]),
                "episodes": [ep.model_dump() for ep in episodes],
            }

    def delete_thread(self, thread_id: str) -> bool:
        with self._lock:
            if self.backend_name == "sqlite" and self._conn is not None:
                cur = self._conn.execute(
                    "DELETE FROM chat_threads WHERE thread_id = ?", (thread_id,)
                )
                self._conn.execute(
                    "DELETE FROM memory_episodes WHERE thread_id = ?", (thread_id,)
                )
                self._conn.commit()
                return cur.rowcount > 0
            existed = thread_id in self._threads
            self._threads.pop(thread_id, None)
            for eid in [k for k, v in self._episodes.items() if v["thread_id"] == thread_id]:
                self._episodes.pop(eid, None)
            return existed

    def clear_all(self) -> None:
        with self._lock:
            if self.backend_name == "sqlite" and self._conn is not None:
                self._conn.execute("DELETE FROM chat_threads")
                self._conn.execute("DELETE FROM memory_episodes")
                self._conn.commit()
            self._threads.clear()
            self._episodes.clear()

    def episode_count(self) -> int:
        with self._lock:
            if self.backend_name == "sqlite" and self._conn is not None:
                cur = self._conn.execute("SELECT COUNT(*) FROM memory_episodes")
                row = cur.fetchone()
                return int(row[0]) if row else 0
            return len(self._episodes)

    # ------------------------------------------------------------------
    # Episodic Memory Storage & Hybrid Retrieval
    # ------------------------------------------------------------------
    def _episodes_for_thread(self, thread_id: str) -> list[MemoryEpisode]:
        if self.backend_name == "sqlite" and self._conn is not None:
            cur = self._conn.execute(
                "SELECT id, thread_id, user_query, standalone_query, answer_summary, entities_json, sources_json, timestamp "
                "FROM memory_episodes WHERE thread_id = ? ORDER BY timestamp DESC",
                (thread_id,),
            )
            return [
                MemoryEpisode(
                    id=r[0],
                    thread_id=r[1],
                    user_query=r[2],
                    standalone_query=r[3],
                    answer_summary=r[4],
                    entities=json.loads(r[5] or "[]"),
                    sources=json.loads(r[6] or "[]"),
                    timestamp=float(r[7]),
                )
                for r in cur.fetchall()
            ]
        items = [v for v in self._episodes.values() if v["thread_id"] == thread_id]
        items.sort(key=lambda x: x["timestamp"], reverse=True)
        return [
            MemoryEpisode(
                id=v["id"],
                thread_id=v["thread_id"],
                user_query=v["user_query"],
                standalone_query=v["standalone_query"],
                answer_summary=v["answer_summary"],
                entities=list(v["entities"]),
                sources=list(v["sources"]),
                timestamp=float(v["timestamp"]),
            )
            for v in items
        ]

    def _all_episodes_raw(self, thread_id: str | None = None, include_global: bool = True) -> list[dict[str, Any]]:
        if self.backend_name == "sqlite" and self._conn is not None:
            if include_global or not thread_id:
                cur = self._conn.execute(
                    "SELECT id, thread_id, user_query, standalone_query, answer_summary, entities_json, sources_json, embedding_json, timestamp "
                    "FROM memory_episodes ORDER BY timestamp DESC LIMIT 200"
                )
            else:
                cur = self._conn.execute(
                    "SELECT id, thread_id, user_query, standalone_query, answer_summary, entities_json, sources_json, embedding_json, timestamp "
                    "FROM memory_episodes WHERE thread_id = ? ORDER BY timestamp DESC LIMIT 200",
                    (thread_id,),
                )
            return [
                {
                    "id": r[0],
                    "thread_id": r[1],
                    "user_query": r[2],
                    "standalone_query": r[3],
                    "answer_summary": r[4],
                    "entities": json.loads(r[5] or "[]"),
                    "sources": json.loads(r[6] or "[]"),
                    "embedding": json.loads(r[7] or "[]"),
                    "timestamp": float(r[8]),
                }
                for r in cur.fetchall()
            ]
        vals = list(self._episodes.values())
        if not include_global and thread_id:
            vals = [v for v in vals if v["thread_id"] == thread_id]
        vals.sort(key=lambda x: x["timestamp"], reverse=True)
        return vals[:200]

    def retrieve_episodes(
        self,
        query: str,
        thread_id: str | None = None,
        k: int | None = None,
        include_global: bool = True,
        min_score: float = 0.15,
    ) -> list[MemoryEpisode]:
        k = k if k is not None else self.settings.memory_top_k_episodes
        if not query.strip():
            return []
        with self._lock:
            candidates = self._all_episodes_raw(thread_id=thread_id, include_global=include_global)
        if not candidates:
            return []

        q_vec = self.embedder.embed([query])[0]
        q_tokens = content_token_set(query)
        q_low = query.lower()

        scored: list[MemoryEpisode] = []
        for ep in candidates:
            ep_text = f"{ep['user_query']} {ep['standalone_query']} {ep['answer_summary']} {' '.join(ep['entities'])}"
            ep_tokens = content_token_set(ep_text)
            cos = _cosine(q_vec, ep.get("embedding") or [])
            lex = (len(q_tokens & ep_tokens) / max(len(q_tokens), 1)) if q_tokens else 0.0
            ent_hit = 0.0
            if ep["entities"]:
                hits = sum(1 for e in ep["entities"] if e.lower() in q_low)
                ent_hit = min(1.0, hits / max(min(len(ep["entities"]), 2), 1))

            score = 0.50 * cos + 0.30 * lex + 0.20 * ent_hit
            if thread_id and ep["thread_id"] == thread_id:
                score *= 1.15
            score = round(min(1.0, score), 4)
            if score < min_score:
                continue

            scored.append(
                MemoryEpisode(
                    id=ep["id"],
                    thread_id=ep["thread_id"],
                    user_query=ep["user_query"],
                    standalone_query=ep["standalone_query"],
                    answer_summary=ep["answer_summary"],
                    entities=list(ep["entities"]),
                    sources=list(ep["sources"]),
                    timestamp=float(ep["timestamp"]),
                    score=score,
                )
            )

        scored.sort(key=lambda e: (-e.score, -e.timestamp))
        return scored[:k]

    def load_context(self, thread_id: str, query: str) -> dict[str, Any]:
        """Load recent window turns, rolling summary, active entities, and recalled episodes."""
        with self._lock:
            rec = self._get_thread_raw(thread_id)
        if rec is None:
            recent_turns: list[dict[str, Any]] = []
            rolling_summary = ""
            active_entities: list[str] = []
        else:
            max_msgs = max(2, self.settings.memory_window_turns * 2)
            recent_turns = list(rec["messages"][-max_msgs:])
            rolling_summary = rec["rolling_summary"]
            active_entities = list(rec["active_entities"])

        recalled = self.retrieve_episodes(
            query=query,
            thread_id=thread_id,
            k=self.settings.memory_top_k_episodes,
            include_global=True,
        )
        return {
            "recent_turns": recent_turns,
            "rolling_summary": rolling_summary,
            "active_entities": active_entities,
            "recalled_episodes": [ep.model_dump() for ep in recalled],
        }

    # ------------------------------------------------------------------
    # Coreference & Follow-Up Contextualizer
    # ------------------------------------------------------------------
    def contextualize_query(
        self,
        raw_query: str,
        recent_turns: list[dict[str, Any]],
        active_entities: list[str],
        rolling_summary: str = "",
        llm: LLM | None = None,
        entity_match_count: int = 0,
    ) -> tuple[str, bool]:
        q = raw_query.strip()
        if not q or not recent_turns:
            return q, False

        tokens = content_token_set(q)
        has_coref = bool(_COREF_PRONOUNS.search(q))
        is_elliptical = bool(_ELLIPTICAL_PREFIX.search(q)) and (len(tokens) < 10 or entity_match_count == 0)
        needs_rewrite = has_coref or is_elliptical or (len(tokens) <= 4 and bool(active_entities) and entity_match_count == 0)
        if not needs_rewrite:
            return q, False

        anchor_entities = [e for e in active_entities[:6] if e and e.lower() not in q.lower()][:2]
        deterministic = (
            f"{q} (regarding {', '.join(anchor_entities)})" if anchor_entities else q
        )

        if llm is not None and isinstance(llm, OpenAILLM | OllamaLLM):
            history_lines = [
                f"{m.get('role', 'user').upper()}: {str(m.get('content', ''))[:260]}"
                for m in recent_turns[-6:]
            ]
            system = (
                "Rewrite the user's follow-up question into a self-contained standalone search query "
                "using the conversation history and active entities. Preserve all exact technical IDs, "
                "service names, runbook IDs, and error codes. "
                'Return ONLY valid JSON: {"standalone_query": str}.'
            )
            user_msg = (
                f"Active entities: {', '.join(active_entities[:6])}\n"
                + (f"Summary: {rolling_summary}\n" if rolling_summary else "")
                + "History:\n"
                + "\n".join(history_lines)
                + f"\nFollow-up question: {q}"
            )
            data = generate_json(
                llm,
                system,
                user_msg,
                fallback_fn=lambda: {"standalone_query": deterministic},
            )
            cand = str(data.get("standalone_query") or "").strip()
            if cand and cand.lower() != q.lower():
                return cand, True

        if deterministic != q:
            return deterministic, True
        return q, False

    # ------------------------------------------------------------------
    # Commit Turn & Episodic Memory
    # ------------------------------------------------------------------
    def commit_turn(
        self,
        thread_id: str,
        user_query: str,
        standalone_query: str,
        answer: Answer,
        entities: list[str] | None = None,
        checkpoint_id: str = "",
    ) -> list[str]:
        """Persist turn to thread memory and store an episodic memory if grounded."""
        now = time.time()
        new_entities = [e.strip() for e in (entities or []) if e and e.strip()]
        with self._lock:
            rec = self._get_thread_raw(thread_id)
            if rec is None:
                title = (user_query.strip()[:60] + ("…" if len(user_query.strip()) > 60 else "")) or "New Conversation"
                rec = {
                    "thread_id": thread_id,
                    "title": title,
                    "rolling_summary": "",
                    "active_entities": [],
                    "messages": [],
                    "created_at": now,
                    "updated_at": now,
                }
            elif rec["title"] == "New Conversation" and user_query.strip():
                uq = user_query.strip()
                rec["title"] = uq[:60] + ("…" if len(uq) > 60 else "")

            user_turn = ChatTurn(
                role="user",
                content=user_query,
                timestamp=now,
                standalone_query=standalone_query if standalone_query != user_query else "",
            ).model_dump()
            assistant_turn = ChatTurn(
                role="assistant",
                content=answer.text,
                timestamp=now,
                citations=[Citation(**c.model_dump()) for c in answer.citations],
                standalone_query=standalone_query if standalone_query != user_query else "",
                checkpoint_id=checkpoint_id,
            ).model_dump()
            rec["messages"].extend([user_turn, assistant_turn])

            # Only update active_entities from non-blocked turns
            if not answer.blocked:
                merged_entities: list[str] = []
                for e in [*new_entities, *rec["active_entities"]]:
                    if e.lower() not in {m.lower() for m in merged_entities}:
                        merged_entities.append(e)
                rec["active_entities"] = merged_entities[:8]

            # Update rolling summary when history exceeds configured window
            turn_count = len(rec["messages"]) // 2
            if turn_count > self.settings.memory_window_turns:
                older = rec["messages"][: -(self.settings.memory_window_turns * 2)]
                topics = [
                    str(m.get("content", "")).strip()[:80]
                    for m in older
                    if m.get("role") == "user"
                ][-5:]
                if topics:
                    ents_txt = ", ".join(rec["active_entities"][:5])
                    rec["rolling_summary"] = (
                        f"Earlier topics: {'; '.join(topics)}."
                        + (f" Key entities: {ents_txt}." if ents_txt else "")
                    )

            rec["updated_at"] = now
            self._save_thread_raw(rec)

            # Store episodic memory ONLY for grounded, non-blocked, non-refused answers
            if not answer.blocked and not answer.refused and answer.text.strip():
                ep_id = uuid.uuid4().hex[:12]
                ans_summary = re.sub(r"\s+", " ", answer.text).strip()[:280]
                sources = list(
                    dict.fromkeys(c.source for c in answer.citations if c.source and c.source != "knowledge_graph")
                )[:6]
                embed_input = f"{user_query} {standalone_query} {ans_summary} {' '.join(rec['active_entities'][:6])}"
                ep_vec = self.embedder.embed([embed_input])[0]
                ep_entities = new_entities[:6] or rec["active_entities"][:4]
                if self.backend_name == "sqlite" and self._conn is not None:
                    self._conn.execute(
                        """
                        INSERT INTO memory_episodes
                            (id, thread_id, user_query, standalone_query, answer_summary, entities_json, sources_json, embedding_json, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ep_id,
                            thread_id,
                            user_query,
                            standalone_query,
                            ans_summary,
                            json.dumps(ep_entities),
                            json.dumps(sources),
                            json.dumps(ep_vec),
                            now,
                        ),
                    )
                    self._conn.commit()
                else:
                    self._episodes[ep_id] = {
                        "id": ep_id,
                        "thread_id": thread_id,
                        "user_query": user_query,
                        "standalone_query": standalone_query,
                        "answer_summary": ans_summary,
                        "entities": ep_entities,
                        "sources": sources,
                        "embedding": ep_vec,
                        "timestamp": now,
                    }

            return list(rec["active_entities"])
