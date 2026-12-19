"""Knowledge Graph engine powered by Graphify: dual deterministic + LLM extraction,
Leiden community detection, god nodes, surprising connections, 1-2 hop subgraph retrieval,
and JSON/HTML export.
"""
from __future__ import annotations

import json
import re
import tempfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

import graphify.analyze
import graphify.build
import graphify.cluster
import graphify.export
import networkx as nx

from rag.config import Settings, get_settings
from rag.providers.llm import LLM, OllamaLLM, OpenAILLM, generate_json
from rag.text_utils import content_token_set
from rag.types import (
    BridgeEntity,
    Chunk,
    CrossDocMap,
    DocumentLink,
    GraphEdge,
    GraphNode,
    Scored,
)

# Patterns for deterministic technical entity extraction
_KEBAB_ID = re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+\b")
_INCIDENT_ID = re.compile(r"\bINC-\d{4}-\d+\b")
_RUNBOOK_ID = re.compile(r"\bRB-\d+\b")
_SLA_ID = re.compile(r"\b(?:PCI-DSS-[A-Z0-9.-]+|SLA-[A-Z0-9.-]+|SOC2-[A-Z0-9.-]+)\b")
_PD_ID = re.compile(r"\bPD-[A-Z0-9-]+\b")
_ERR_OR_FLAG = re.compile(r"\b(?:ERR|FF|TLS)_[A-Z0-9_]+\b")
_HANDLE = re.compile(r"@[a-z0-9][a-z0-9-]{1,}\b")
_NAMED_TEAM_OR_ORG = re.compile(
    r"\b(?:Identity-Core|Checkout-Platform|FinInfra-SRE|GlobalRetail-Corp|AegisCloud|SPIFFE|SPIRE)\b"
)
_BACKTICK = re.compile(r"`([A-Za-z0-9_.:/-]{3,40})`")
_MD_LINK = re.compile(r"\[([^\[\]\n]{2,50})\]\(([^)\s]+)\)")
_BARE_URL = re.compile(r"https?://\S+")
_CAMEL_ENTITY = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-zA-Z0-9]+)+\b")
_KNOWN_TECH_COMPONENTS = re.compile(
    r"(?<![A-Za-z0-9_-])(?:etcd|kubelet|kubectl|coredns|systemd|containerd|cri-o|iptables|ipvs|"
    r"envoy|istio|prometheus|grafana|kafka|postgres|postgresql|redis|nginx|"
    r"kubernetes|docker|pod|pods|node|nodes|ingress|service|services|deployment|"
    r"deployments|replicaset|replicasets|networkpolicy|networkpolicies|"
    r"configmap|daemonset|statefulset|clusterip|nodeport|loadbalancer)(?![A-Za-z0-9_-])",
    re.I,
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

_CANONICAL_TECH_CASE: dict[str, str] = {
    "etcd": "etcd",
    "kubelet": "kubelet",
    "kubectl": "kubectl",
    "coredns": "CoreDNS",
    "systemd": "systemd",
    "containerd": "containerd",
    "cri-o": "CRI-O",
    "iptables": "iptables",
    "ipvs": "IPVS",
    "envoy": "Envoy",
    "istio": "Istio",
    "prometheus": "Prometheus",
    "grafana": "Grafana",
    "kafka": "Kafka",
    "postgres": "Postgres",
    "postgresql": "PostgreSQL",
    "redis": "Redis",
    "nginx": "NGINX",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "pod": "Pod",
    "pods": "Pod",
    "node": "Node",
    "nodes": "Node",
    "ingress": "Ingress",
    "service": "Service",
    "services": "Service",
    "deployment": "Deployment",
    "deployments": "Deployment",
    "replicaset": "ReplicaSet",
    "replicasets": "ReplicaSet",
    "networkpolicy": "NetworkPolicy",
    "networkpolicies": "NetworkPolicy",
    "configmap": "ConfigMap",
    "daemonset": "DaemonSet",
    "statefulset": "StatefulSet",
    "clusterip": "ClusterIP",
    "nodeport": "NodePort",
    "loadbalancer": "LoadBalancer",
}

_CANONICAL_SINGULAR: dict[str, tuple[str, str]] = {
    "pods": ("pod", "Pod"),
    "nodes": ("node", "Node"),
    "services": ("service", "Service"),
    "deployments": ("deployment", "Deployment"),
    "replicasets": ("replicaset", "ReplicaSet"),
    "replica-sets": ("replicaset", "ReplicaSet"),
    "networkpolicies": ("networkpolicy", "NetworkPolicy"),
    "network-policies": ("networkpolicy", "NetworkPolicy"),
    "ingresses": ("ingress", "Ingress"),
    "containers": ("container", "Container"),
    "namespaces": ("namespace", "Namespace"),
    "clusters": ("cluster", "Cluster"),
    "configmaps": ("configmap", "ConfigMap"),
    "secrets": ("secret", "Secret"),
    "volumes": ("volume", "Volume"),
    "endpoints": ("endpoint", "Endpoint"),
    "daemonsets": ("daemonset", "DaemonSet"),
    "statefulsets": ("statefulset", "StatefulSet"),
}

_RELATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:depends on|calls|queries|reads from|writes to|stores .* in|falls back to|routes to|uses)\b", re.I), "DEPENDS_ON"),
    (re.compile(r"\b(?:owned by|maintained by|managed by|paged via|owns)\b", re.I), "OWNED_BY"),
    (re.compile(r"\b(?:governed by|violates|subject to|impacts|affects)\b", re.I), "GOVERNED_BY"),
    (re.compile(r"\b(?:mitigated by|resolved by|mitigates|remediated by|runbook)\b", re.I), "MITIGATED_BY"),
    (re.compile(r"\b(?:caused|triggered|led to|causes|cascading)\b", re.I), "CAUSED_BY"),
]

_STOP_KEBAB = {
    "end-to-end", "real-time", "step-by-step", "zero-trust", "multi-hop",
    "single-file", "dark-mode", "well-known", "service-to-service",
    "long-term", "risk-management", "cross-encoder", "tier-1", "in-memory",
    "third-party", "class-action", "pre-installed", "short-term", "first-party",
    "open-source", "ad-free", "co-founder", "follow-up", "question-and-answer",
    "built-in", "high-profile", "so-called", "year-old", "all-time", "e-commerce",
    "full-time", "part-time", "non-profit", "up-to-date", "out-of-the-box",
    "day-to-day", "one-time", "two-year", "five-year", "multi-billion",
    "billion-dollar", "re-elected", "decision-making", "record-breaking",
    "high-level", "low-level", "large-scale", "small-scale", "user-friendly",
    "ai-powered", "antitrust-suit", "search-engine", "opt-out", "opt-in",
    "right-hand", "left-hand", "on-device", "cross-platform", "pay-per-click",
    "re-added", "co-located", "use-case", "key-value", "command-line",
    "cluster-wide", "cluster-level", "high-availability", "highly-available",
    "read-only", "non-existent", "human-readable", "load-balancing",
    "working-with-objects", "services-networking", "access-authn-authz",
    "extend-kubernetes", "concepts", "docs",
}

_NOISE_KEBAB_PREFIXES = (
    "third-", "first-", "second-", "pre-", "non-", "short-", "long-",
    "real-", "open-", "ad-", "full-", "part-", "high-", "low-",
    "well-", "self-", "so-", "all-", "one-", "two-", "three-", "four-", "five-",
    "re-", "co-",
)
_NOISE_KEBAB_SUFFIXES = (
    "-party", "-action", "-installed", "-term", "-source", "-free", "-time",
    "-related", "-based", "-driven", "-powered", "-like", "-style", "-level",
    "-scale", "-old", "-long", "-wide", "-making", "-friendly", "-known",
    "-looking", "-backed", "-funded", "-led", "-run", "-up", "-out", "-in",
)
_TECH_KEBAB_HINTS = (
    "-svc", "-gateway", "-cluster", "-primary", "-replica", "-scorer",
    "-service", "-api", "-worker", "-db", "-ledger", "-cache", "-proxy",
    "-router", "-engine", "-node", "-pod", "-pool", "-store", "-queue",
    "-bus", "-auth", "-token", "-flag", "-config", "-metric", "-alert",
)

_KNOWN_ENTITIES = re.compile(
    r"\b(?:"
    r"Google\s+Search|Google\s+Play|App\s+Store|Play\s+Store|Epic\s+Games|"
    r"Sam\s+Bankman-Fried|Sam\s+Altman|Tim\s+Sweeney|Sundar\s+Pichai|"
    r"Eddy\s+Cue|Tim\s+Cook|Satya\s+Nadella|The\s+Verge|Sherman\s+Act|"
    r"Alameda\s+Research|Helena\s+World\s+Chronicle|Knowledge\s+Graph|"
    r"Search\s+Generative\s+Experience|U\.S\.\s+District\s+Court|Supreme\s+Court|"
    r"Wall\s+Street\s+Journal|New\s+York\s+Times|"
    r"Google|Apple|Alphabet|Android|OpenAI|ChatGPT|TechCrunch|DOJ|FTX|"
    r"Microsoft|Meta|Amazon|Nvidia|Anthropic|TikTok|YouTube|Gmail|Pixel|"
    r"iPhone|iOS|Bing|DuckDuckGo|Fortnite|Binance|SEC|FTC|SBF|SGE|Bard|"
    r"Gemini|Chrome|Safari|Firefox|LinkedIn|Flexport|Trump|Bloomberg|Reuters"
    r")\b"
)
_ACRONYM_ENTITY = re.compile(r"(?<![A-Za-z0-9_-])[A-Z]{3,8}(?![A-Za-z0-9_-])")
_MULTI_WORD_PROPER = re.compile(
    r"\b[A-Z][a-zA-Z0-9'’.-]+(?:-[A-Z][a-zA-Z0-9'’.-]+)*"
    r"(?:\s+(?:of|the|and|for|v\.|vs\.|[A-Z][a-zA-Z0-9'’.-]+(?:-[A-Z][a-zA-Z0-9'’.-]+)*)){1,3}\b"
)

_STOP_ACRONYMS = {
    "THE", "AND", "FOR", "BUT", "NOT", "ARE", "WAS", "ALL", "NEW", "NOW",
    "URL", "PDF", "HTML", "JSON", "HTTP", "HTTPS", "UTC", "GMT", "EST", "PST",
    "CEO", "CFO", "CTO", "COO", "USA", "USD", "EUR", "FAQ", "FYI", "DIY",
    "TBD", "ETA", "TBA", "YOU", "OUR", "HIS", "HER", "WHO", "WHY", "HOW",
    "CAN", "HAS", "HAD", "OUT", "OFF", "ONE", "TWO", "TEN", "BIG", "TOP",
    "NAME", "AGE", "READY", "STATUS", "RESTARTS", "PORTS", "TYPE", "SELECTOR",
    "DESIRED", "CURRENT", "AVAILABLE", "NAMESPACE", "NODE", "NOMINATED",
    "READINESS", "GATES", "ENDPOINTS", "DATA", "COMPLETIONS", "DURATION",
    "CONTAINERS", "IMAGES",
}

_LEADING_STARTERS = {
    "the", "a", "an", "in", "on", "at", "for", "by", "with", "from", "as",
    "but", "and", "or", "if", "when", "while", "after", "before", "during",
    "however", "meanwhile", "also", "new", "more", "most", "many", "some",
    "all", "this", "that", "these", "those", "it", "he", "she", "they", "we",
    "you", "his", "her", "their", "our", "there", "here", "what", "which",
    "who", "where", "why", "how", "source", "author", "published", "category",
    "url", "hiya", "welcome", "week", "early", "late",
    "each", "every", "any", "both", "either", "neither", "such", "other",
    "another", "per", "via", "within", "without", "across", "between",
    "through", "into", "onto", "upon", "about", "over", "under",
}

_STOP_PROPER_SINGLE = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "week", "review", "most",
    "read", "source", "author", "published", "category", "url", "court",
    "district", "company", "news", "today", "yesterday", "tomorrow", "first",
    "second", "third", "last", "next", "search", "publisher", "publishers",
    "technology", "business", "market", "industry", "report", "update",
    "manage", "manages", "run", "runs", "ensure", "ensures", "maintain",
    "maintains", "provide", "provides", "define", "defines", "allow",
    "allows", "use", "uses", "create", "creates", "check", "checks",
    "note", "see", "example", "overview",
}

_ORG_LABELS = {
    "google", "apple", "epic games", "alphabet", "openai", "ftx", "microsoft",
    "meta", "amazon", "nvidia", "anthropic", "tiktok", "alameda research",
    "binance", "helena world chronicle", "doj", "sec", "ftc",
    "u.s. district court", "supreme court", "flexport",
}
_PUB_LABELS = {
    "techcrunch", "the verge", "wall street journal", "new york times",
    "bloomberg", "reuters",
}
_PERSON_LABELS = {
    "sam bankman-fried", "sbf", "sam altman", "tim sweeney", "sundar pichai",
    "eddy cue", "tim cook", "satya nadella", "trump",
}
_PRODUCT_LABELS = {
    "chatgpt", "android", "iphone", "ios", "pixel", "gmail", "youtube",
    "chrome", "safari", "firefox", "fortnite", "google search", "app store",
    "play store", "google play", "bard", "gemini", "knowledge graph",
    "search generative experience", "sge", "bing", "duckduckgo", "linkedin",
}
_LAW_LABELS = {"sherman act"}


def _is_noise_kebab(tok: str) -> bool:
    low = tok.lower()
    if low in _STOP_KEBAB:
        return True
    if any(ch.isdigit() for ch in low):
        return False
    if any(hint in low for hint in _TECH_KEBAB_HINTS):
        return False
    if low.startswith(_NOISE_KEBAB_PREFIXES) or low.endswith(_NOISE_KEBAB_SUFFIXES):
        return True
    return False


def humanize_source_title(source: str) -> str:
    """Convert a raw file path or source string into a readable title."""
    stem = Path(source).stem or source
    cleaned = re.sub(r"^\d+_", "", stem).replace("_", " ").strip()
    return cleaned.title() if cleaned else source


def _norm_id(label: str) -> str:
    nid = re.sub(r"[^a-z0-9_-]+", "-", label.strip().lower()).strip("-")
    if nid in _CANONICAL_SINGULAR:
        return _CANONICAL_SINGULAR[nid][0]
    return nid


def _classify_entity(label: str) -> str:
    low = label.lower()
    if label.startswith("INC-"):
        return "Incident"
    if label.startswith("RB-"):
        return "Runbook"
    if "sla" in low or label.startswith(("PCI-", "SOC2-")):
        return "SLA"
    if label.startswith("@") or label.startswith("PD-") or any(
        t in low for t in ("identity-core", "checkout-platform", "fininfra", "team", "sre")
    ):
        return "Team"
    if any(k in low for k in ("-svc", "-gateway", "-scorer", "-service", "-api", "-worker")):
        return "Service"
    if any(k in low for k in ("redis", "postgres", "cockroach", "replica", "cluster", "-db")):
        return "Database"
    if label.startswith(("ERR_", "TLS_")) or any(k in low for k in ("latency", "503", "504", "ttl")):
        return "Metric"
    if low in _PUB_LABELS:
        return "Publication"
    if low in _PERSON_LABELS:
        return "Person"
    if low in _PRODUCT_LABELS:
        return "Product"
    if low in _LAW_LABELS:
        return "Law"
    if low in _ORG_LABELS:
        return "Organization"
    return "Concept"


class KnowledgeGraph:
    """In-memory + JSON-persistent Knowledge Graph with 1-2 hop retrieval."""

    def __init__(self, settings: Settings | None = None, llm: LLM | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self._edge_keys: set[tuple[str, str, str]] = set()
        self.chunk_map: dict[str, Chunk] = {}
        self._nx_graph: nx.Graph | None = None
        self._raw_comms: dict[int, list[str]] = {}
        self._community_labels: dict[int, str] = {}
        self._cohesion_scores: dict[int, float] = {}
        self.communities: list[dict[str, Any]] = []
        self.god_nodes: list[dict[str, Any]] = []
        self.surprising_connections: list[dict[str, Any]] = []
        self.suggested_questions: list[dict[str, Any]] = []

    def clear(self) -> None:
        self.nodes.clear()
        self.edges.clear()
        self._edge_keys.clear()
        self.chunk_map.clear()
        self._nx_graph = None
        self._raw_comms = {}
        self._community_labels = {}
        self._cohesion_scores = {}
        self.communities = []
        self.god_nodes = []
        self.surprising_connections = []
        self.suggested_questions = []

    def _upsert_node(
        self,
        label: str,
        entity_type: str | None = None,
        description: str = "",
        chunk: Chunk | None = None,
    ) -> str:
        nid = _norm_id(label)
        if not nid:
            return ""
        raw_nid = re.sub(r"[^a-z0-9_-]+", "-", label.strip().lower()).strip("-")
        canonical_label = label.strip()
        if raw_nid in _CANONICAL_SINGULAR:
            nid, canonical_label = _CANONICAL_SINGULAR[raw_nid]
        elif canonical_label.lower() in _CANONICAL_TECH_CASE:
            canonical_label = _CANONICAL_TECH_CASE[canonical_label.lower()]
        etype = entity_type or _classify_entity(canonical_label)
        if nid not in self.nodes:
            self.nodes[nid] = GraphNode(
                id=nid,
                label=canonical_label,
                entity_type=etype,
                description=description.strip(),
                source_chunks=[chunk.id] if chunk else [],
                sources=[chunk.source] if chunk else [],
            )
        else:
            node = self.nodes[nid]
            if description and not node.description:
                node.description = description.strip()
            if chunk:
                if chunk.id not in node.source_chunks:
                    node.source_chunks.append(chunk.id)
                if chunk.source not in node.sources:
                    node.sources.append(chunk.source)
        return nid

    def _add_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        weight: float = 1.0,
        chunk: Chunk | None = None,
        confidence: Literal["EXTRACTED", "INFERRED", "AMBIGUOUS"] = "EXTRACTED",
        confidence_score: float = 1.0,
    ) -> None:
        if not source_id or not target_id or source_id == target_id:
            return
        key = (source_id, target_id, relation)
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self.edges.append(
            GraphEdge(
                source=source_id,
                target=target_id,
                relation=relation,
                weight=weight,
                confidence=confidence,
                confidence_score=confidence_score,
                evidence_chunk_id=chunk.id if chunk else "",
                source_doc=chunk.source if chunk else "",
            )
        )

    def _extract_entities_from_text(self, text: str) -> list[str]:
        positioned: list[tuple[int, str]] = []
        seen: set[str] = set()

        def _add(val: str, pos: int = 10**6) -> None:
            v = re.sub(r"[’']s$", "", val.strip().strip("`.,:;()[]\"'“”‘’"))
            if not v or "/" in v or v.lower().startswith("http"):
                return
            if v.lower() in _CANONICAL_TECH_CASE:
                v = _CANONICAL_TECH_CASE[v.lower()]
            nid = _norm_id(v)
            if not nid or len(nid) < 3 or nid in _STOP_KEBAB or nid in seen:
                return
            if nid in _CANONICAL_SINGULAR:
                nid, v = _CANONICAL_SINGULAR[nid]
                if nid in seen:
                    return
            seen.add(nid)
            positioned.append((pos, v))

        # 0. Extract explicit Markdown link anchors first, then strip link URLs
        for m in _MD_LINK.finditer(text):
            anchor = m.group(1).strip().strip("`")
            if not anchor or len(anchor) > 40:
                continue
            low_a = anchor.lower()
            if (
                low_a in _CANONICAL_TECH_CASE
                or _KEBAB_ID.fullmatch(anchor)
                and not _is_noise_kebab(anchor)
                or _CAMEL_ENTITY.fullmatch(anchor)
                or _ACRONYM_ENTITY.fullmatch(anchor)
                and anchor not in _STOP_ACRONYMS
            ):
                _add(anchor, m.start())

        clean_text = _BARE_URL.sub(" ", _MD_LINK.sub(r"\1", text))

        # 1. Technical / SRE deterministic patterns
        for pat in (
            _INCIDENT_ID,
            _RUNBOOK_ID,
            _SLA_ID,
            _PD_ID,
            _ERR_OR_FLAG,
            _NAMED_TEAM_OR_ORG,
            _HANDLE,
        ):
            for m in pat.finditer(clean_text):
                _add(m.group(0), m.start())

        for m in _KEBAB_ID.finditer(clean_text):
            tok = m.group(0)
            if not _is_noise_kebab(tok):
                _add(tok, m.start())

        for m in _KNOWN_TECH_COMPONENTS.finditer(clean_text):
            _add(m.group(0), m.start())

        for m in _CAMEL_ENTITY.finditer(clean_text):
            _add(m.group(0), m.start())

        for m in _BACKTICK.finditer(clean_text):
            tok = m.group(1)
            if "=" in tok:
                tok = tok.split("=", 1)[0]
            if re.match(r"^[A-Za-z0-9_.-]+$", tok) and any(c.isalpha() for c in tok):
                if tok.upper() not in _STOP_ACRONYMS and not _is_noise_kebab(tok):
                    _add(tok, m.start())

        # 2. Known real-world Named Entities (organizations, people, products, publications, laws)
        for m in _KNOWN_ENTITIES.finditer(clean_text):
            _add(m.group(0), m.start())

        # 3. Capitalized acronyms (DOJ, FTX, SEC, FTC, SBF, SGE, etc.)
        for m in _ACRONYM_ENTITY.finditer(clean_text):
            acr = m.group(0)
            if acr not in _STOP_ACRONYMS:
                _add(acr, m.start())

        # 4. General capitalized multi-word proper nouns
        for m in _MULTI_WORD_PROPER.finditer(clean_text):
            phrase = re.sub(r"[’']s$", "", m.group(0).strip().strip(".,:;()[]\"'“”‘’"))
            words = phrase.split()
            if phrase.lower() not in _PUB_LABELS:
                while words and words[0].lower() in _LEADING_STARTERS:
                    words.pop(0)
                while words and words[-1].lower() in {"of", "the", "and", "for", "in", "on", "at", "to"}:
                    words.pop()
            if not words:
                continue
            cleaned = " ".join(words)
            if len(words) == 1 and cleaned.lower() in _STOP_PROPER_SINGLE:
                continue
            if len(cleaned) >= 3:
                _add(cleaned, m.start())

        positioned.sort(key=lambda item: item[0])
        return [val for _, val in positioned]

    def _extract_deterministic(self, chunk: Chunk) -> None:
        sentences = [s.strip() for s in _SENT_SPLIT.split(chunk.text) if s.strip()]
        chunk_entities: list[str] = []

        for sent in sentences:
            ents = self._extract_entities_from_text(sent)
            sent_ids: list[str] = []
            for ent in ents:
                nid = self._upsert_node(ent, chunk=chunk, description=sent[:180])
                if nid:
                    sent_ids.append(nid)
                    if nid not in chunk_entities:
                        chunk_entities.append(nid)

            if len(sent_ids) >= 2:
                rel = "RELATED_TO"
                weight = 0.65
                confidence: Literal["EXTRACTED", "INFERRED", "AMBIGUOUS"] = "INFERRED"
                confidence_score = 0.65
                for pat, rel_name in _RELATION_PATTERNS:
                    if pat.search(sent):
                        rel = rel_name
                        weight = 1.0
                        confidence = "EXTRACTED"
                        confidence_score = 0.95
                        break
                # Connect primary entity to others in the sentence
                anchor = sent_ids[0]
                for other in sent_ids[1:5]:
                    self._add_edge(
                        anchor,
                        other,
                        rel,
                        weight=weight,
                        chunk=chunk,
                        confidence=confidence,
                        confidence_score=confidence_score,
                    )

        # Link consecutive entities across the chunk if no direct sentence edge exists
        if len(chunk_entities) >= 2:
            anchor = chunk_entities[0]
            for other in chunk_entities[1:6]:
                if (anchor, other, "DEPENDS_ON") not in self._edge_keys and (
                    other,
                    anchor,
                    "DEPENDS_ON",
                ) not in self._edge_keys:
                    self._add_edge(
                        anchor,
                        other,
                        "RELATED_TO",
                        weight=0.65,
                        chunk=chunk,
                        confidence="INFERRED",
                        confidence_score=0.65,
                    )

    def _extract_with_llm(self, chunk: Chunk, llm: LLM) -> None:
        if not isinstance(llm, OpenAILLM | OllamaLLM) or not self.settings.enable_llm_graph:
            return

        system = (
            "Extract a concise knowledge graph from the technical document chunk. "
            'Return ONLY valid JSON: {"entities": [{"label": str, "type": '
            '"Service|Database|Team|SLA|Incident|Runbook|Metric|Concept", "description": str}], '
            '"relations": [{"source": str, "target": str, "relation": str}]}.'
        )
        user = f"Source: {chunk.source}\nText:\n{chunk.text[:1500]}"
        data = generate_json(llm, system, user, fallback_fn=lambda: {"entities": [], "relations": []})

        for ent in data.get("entities", [])[:12]:
            if isinstance(ent, dict) and ent.get("label"):
                self._upsert_node(
                    str(ent["label"]),
                    entity_type=str(ent.get("type") or _classify_entity(str(ent["label"]))),
                    description=str(ent.get("description") or ""),
                    chunk=chunk,
                )
        for rel in data.get("relations", [])[:16]:
            if isinstance(rel, dict) and rel.get("source") and rel.get("target"):
                s_id = self._upsert_node(str(rel["source"]), chunk=chunk)
                t_id = self._upsert_node(str(rel["target"]), chunk=chunk)
                r_name = str(rel.get("relation") or "RELATED_TO").upper().replace(" ", "_")
                self._add_edge(
                    s_id,
                    t_id,
                    r_name,
                    weight=1.0,
                    chunk=chunk,
                    confidence="EXTRACTED",
                    confidence_score=0.95,
                )

    def ingest_chunks(self, chunks: list[Chunk], use_llm: bool = False) -> None:
        """Extract entities & relations from chunks and rebuild Graphify analytics."""
        for chunk in chunks:
            self.chunk_map[chunk.id] = chunk
            self._extract_deterministic(chunk)
            if use_llm and self.llm is not None:
                self._extract_with_llm(chunk, self.llm)
        self._rebuild_with_graphify()

    def _recompute_communities(self) -> None:
        """Backward-compatible alias that rebuilds communities and analytics via Graphify."""
        self._rebuild_with_graphify()

    def _rebuild_with_graphify(self) -> None:
        if not self.nodes:
            self._nx_graph = None
            self._raw_comms = {}
            self._community_labels = {}
            self._cohesion_scores = {}
            self.communities = []
            self.god_nodes = []
            self.surprising_connections = []
            self.suggested_questions = []
            return

        extraction = {
            "nodes": [
                {
                    "id": n.id,
                    "label": n.label,
                    "file_type": "document",
                    "source_file": n.sources[0] if n.sources else "corpus",
                    "entity_type": n.entity_type,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation,
                    "confidence": e.confidence,
                    "confidence_score": e.confidence_score,
                    "source_file": e.source_doc or "corpus",
                    "weight": e.weight,
                }
                for e in self.edges
            ],
        }

        self._nx_graph = graphify.build.build_from_json(extraction, dedup=False)
        self._raw_comms = graphify.cluster.cluster(self._nx_graph, resolution=0.3)
        self._cohesion_scores = graphify.cluster.score_all(self._nx_graph, self._raw_comms)

        degrees = dict(self._nx_graph.degree())
        self._community_labels = {}
        for cid, nids in self._raw_comms.items():
            ranked = sorted(nids, key=lambda nid: (-degrees.get(nid, 0), nid))
            top_labels = [
                self.nodes[nid].label if nid in self.nodes else nid for nid in ranked[:2]
            ]
            self._community_labels[cid] = " & ".join(top_labels) if top_labels else f"Community {cid + 1}"

        for nid, node in self.nodes.items():
            node.degree = int(degrees.get(nid, 0))
            node.is_god_node = False

        for cid, nids in self._raw_comms.items():
            label = self._community_labels.get(cid, f"Community {cid + 1}")
            cohesion = round(float(self._cohesion_scores.get(cid, 0.0)), 4)
            for nid in nids:
                if nid in self.nodes:
                    self.nodes[nid].community_id = cid + 1
                    self.nodes[nid].community_label = label
                    self.nodes[nid].cohesion = cohesion

        self.god_nodes = graphify.analyze.god_nodes(self._nx_graph, top_n=8)
        god_ids = {g["id"] for g in self.god_nodes if isinstance(g, dict) and "id" in g}
        for gid in god_ids:
            if gid in self.nodes:
                self.nodes[gid].is_god_node = True

        self.surprising_connections = graphify.analyze.surprising_connections(
            self._nx_graph, self._raw_comms, top_n=8
        )
        self.suggested_questions = graphify.analyze.suggest_questions(
            self._nx_graph, self._raw_comms, self._community_labels
        )

        self.communities = [
            {
                "community_id": cid + 1,
                "label": self._community_labels.get(cid, f"Community {cid + 1}"),
                "size": len(nids),
                "cohesion": round(float(self._cohesion_scores.get(cid, 0.0)), 4),
                "nodes": list(nids),
            }
            for cid, nids in sorted(self._raw_comms.items())
        ]

    def export_graphify_html(self, output_path: str | Path | None = None) -> str:
        """Render interactive Graphify HTML explorer and return HTML string."""
        if self._nx_graph is None or len(self._nx_graph.nodes) == 0:
            html = (
                "<!doctype html><html><body style='font-family:sans-serif;padding:2rem;"
                "background:#0f172a;color:#e2e8f0;'><h2>InsightRAG Graphify Explorer</h2>"
                "<p>No knowledge graph nodes ingested yet. Load sample corpus or upload documents.</p>"
                "</body></html>"
            )
            if output_path is not None:
                Path(output_path).write_text(html, encoding="utf-8")
            return html

        target = (
            Path(output_path)
            if output_path is not None
            else Path(tempfile.gettempdir()) / "insightrag_graphify.html"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        graphify.export.to_html(
            self._nx_graph,
            self._raw_comms,
            str(target),
            community_labels=self._community_labels,
        )
        return target.read_text(encoding="utf-8")

    def export_graphify_json(self, output_path: str | Path) -> None:
        """Export Graphify JSON representation to output_path."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self._nx_graph is None or len(self._nx_graph.nodes) == 0:
            target.write_text(json.dumps({"nodes": [], "links": []}, indent=2), encoding="utf-8")
            return
        graphify.export.to_json(
            self._nx_graph,
            self._raw_comms,
            str(target),
            force=True,
            community_labels=self._community_labels,
        )

    def _entity_in_query(self, nid: str, label_low: str, q_low: str, q_norm: str) -> bool:
        # Whole-identifier boundary matching prevents 'api' matching 'kube-apiserver'
        # or 'age' matching 'manage'.
        candidates = {label_low, nid}
        for cand in candidates:
            if not cand:
                continue
            escaped = re.escape(cand)
            pat = rf"(?<![a-z0-9_-]){escaped}(?:s|es)?(?![a-z0-9_-])"
            if re.search(pat, q_low):
                return True
            cand_norm = re.sub(r"[^a-z0-9_-]+", "-", cand).strip("-")
            if cand_norm:
                pat_norm = rf"(?<![a-z0-9_-]){re.escape(cand_norm)}(?:s|es)?(?![a-z0-9_-])"
                if re.search(pat_norm, q_norm):
                    return True
        return False

    def match_entities(self, query: str, top_k: int | None = None) -> list[tuple[str, float]]:
        """Find seed entity IDs in the graph matching the query with boundary safety."""
        top_k = top_k or self.settings.graph_top_k_entities
        q_low = query.lower()
        q_norm_dot = re.sub(r"\.", "-", q_low)
        q_tokens = content_token_set(query)
        q_tokens_canonical = {_CANONICAL_SINGULAR[t][0] if t in _CANONICAL_SINGULAR else t for t in q_tokens}
        scored: list[tuple[str, float]] = []

        for nid, node in self.nodes.items():
            score = 0.0
            label_low = node.label.lower()
            if self._entity_in_query(nid, label_low, q_low, q_norm_dot):
                # Prefer specific multi-char/typed identifiers over short generic acronyms
                is_short_generic = len(nid) <= 3 and node.entity_type == "Concept"
                score = 0.92 if is_short_generic else 1.0
            else:
                node_tokens = content_token_set(f"{node.label}")
                node_tokens_canon = {
                    _CANONICAL_SINGULAR[t][0] if t in _CANONICAL_SINGULAR else t for t in node_tokens
                }
                if q_tokens_canonical and node_tokens_canon:
                    overlap = len(q_tokens_canonical & node_tokens_canon)
                    if overlap > 0:
                        score = min(0.85, 0.35 + 0.15 * overlap)
            if score > 0:
                scored.append((nid, score))

        scored.sort(key=lambda x: (-x[1], -len(x[0]), -self.nodes[x[0]].degree, x[0]))
        return scored[:top_k]

    def get_node_details(self, node_id: str, hops: int = 1) -> dict[str, Any]:
        """Return rich ego-network details for interactive Graph Network browsing."""
        nid = node_id if node_id in self.nodes else _norm_id(node_id)
        if nid not in self.nodes:
            # Case-insensitive label fallback
            low = node_id.strip().lower()
            matched = next((k for k, v in self.nodes.items() if v.label.lower() == low), None)
            if matched is None:
                raise KeyError(f"Graph node not found: {node_id}")
            nid = matched

        node = self.nodes[nid]
        doc_meta = self._collect_doc_meta()

        adj: dict[str, list[tuple[str, GraphEdge, str]]] = defaultdict(list)
        for edge in self.edges:
            adj[edge.source].append((edge.target, edge, "outgoing"))
            adj[edge.target].append((edge.source, edge, "incoming"))

        distances: dict[str, int] = {nid: 0}
        neighbor_entries: list[dict[str, Any]] = []
        seen_neighbors: set[str] = set()
        ego_edges: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        queue: deque[tuple[str, int]] = deque([(nid, 0)])

        while queue:
            cur, depth = queue.popleft()
            if depth >= max(1, min(hops, 3)):
                continue
            for nxt, edge, direction in adj.get(cur, []):
                ek = (edge.source, edge.target, edge.relation)
                if ek not in seen_edges:
                    seen_edges.add(ek)
                    ego_edges.append(edge.model_dump())
                if nxt not in distances:
                    distances[nxt] = depth + 1
                    queue.append((nxt, depth + 1))
                if nxt != nid and nxt not in seen_neighbors and nxt in self.nodes:
                    seen_neighbors.add(nxt)
                    nb = self.nodes[nxt]
                    neighbor_entries.append(
                        {
                            "id": nb.id,
                            "label": nb.label,
                            "entity_type": nb.entity_type,
                            "degree": nb.degree,
                            "hop_distance": depth + 1,
                            "relation": edge.relation,
                            "direction": direction,
                            "confidence": edge.confidence,
                            "source_doc": edge.source_doc,
                            "source_title": doc_meta.get(edge.source_doc, {}).get(
                                "title", humanize_source_title(edge.source_doc)
                            )
                            if edge.source_doc
                            else "",
                        }
                    )

        neighbor_entries.sort(key=lambda x: (x["hop_distance"], -x["degree"], x["label"]))

        chunks: list[dict[str, Any]] = []
        for cid in node.source_chunks[:6]:
            chunk = self.chunk_map.get(cid)
            if not chunk:
                continue
            meta = chunk.metadata or {}
            text_clean = re.sub(r"\s+", " ", chunk.text).strip()
            chunks.append(
                {
                    "chunk_id": chunk.id,
                    "source": chunk.source,
                    "title": str(meta.get("title") or humanize_source_title(chunk.source)),
                    "snippet": (text_clean[:280] + "...") if len(text_clean) > 280 else text_clean,
                }
            )

        doc_titles = [
            doc_meta.get(src, {}).get("title", humanize_source_title(src)) for src in node.sources
        ]
        suggested_prompts = [
            f"What role does {node.label} play across the documented architecture?"
        ]
        if neighbor_entries:
            top_nb = neighbor_entries[0]["label"]
            suggested_prompts.append(
                f"How does {node.label} interact with {top_nb}?"
            )
        if len(node.sources) >= 2:
            suggested_prompts.append(
                f"Compare how {node.label} is described across all linked documents."
            )

        return {
            "node": {
                **node.model_dump(),
                "document_titles": doc_titles,
            },
            "neighbors": neighbor_entries[:24],
            "edges": ego_edges[:60],
            "chunks": chunks,
            "bridge_info": {
                "is_bridge": len(node.sources) >= 2,
                "doc_count": len(node.sources),
                "documents": doc_titles,
            },
            "suggested_prompts": suggested_prompts,
        }

    def retrieve(
        self,
        query: str,
        k: int = 6,
        hops: int | None = None,
    ) -> tuple[list[Scored], dict[str, Any]]:
        """Perform 1-2 hop subgraph traversal from matched seed entities."""
        hops = hops if hops is not None else self.settings.graph_max_hops
        seeds = self.match_entities(query)
        if not seeds or not self.nodes:
            return [], {
                "nodes": [],
                "edges": [],
                "seed_entities": [],
                "communities_hit": [],
                "god_nodes_hit": [],
            }

        # Build undirected adjacency for multi-hop traversal while keeping original edge objects
        adj: dict[str, list[tuple[str, GraphEdge]]] = defaultdict(list)
        for edge in self.edges:
            adj[edge.source].append((edge.target, edge))
            adj[edge.target].append((edge.source, edge))

        visited_nodes: dict[str, float] = {}
        traversed_edges: list[GraphEdge] = []
        seen_edge_keys: set[tuple[str, str, str]] = set()
        queue: deque[tuple[str, int, float]] = deque()

        for sid, sweight in seeds:
            visited_nodes[sid] = sweight
            queue.append((sid, 0, sweight))

        while queue:
            cur, depth, cur_score = queue.popleft()
            if depth >= hops:
                continue
            decay = 1.0 if depth == 0 else 0.75
            neighbors = adj.get(cur, [])
            if depth >= 1 and len(neighbors) > 14:
                neighbors = sorted(neighbors, key=lambda pair: (-pair[1].weight, pair[0]))[:14]
            for nxt, edge in neighbors:
                ek = (edge.source, edge.target, edge.relation)
                if ek not in seen_edge_keys:
                    seen_edge_keys.add(ek)
                    traversed_edges.append(edge)
                nxt_score = cur_score * edge.weight * decay
                if nxt_score > visited_nodes.get(nxt, 0.0):
                    visited_nodes[nxt] = nxt_score
                    queue.append((nxt, depth + 1, nxt_score))

        # Rank supporting source chunks from traversed edges and visited nodes
        chunk_scores: dict[str, float] = {}
        for edge in traversed_edges:
            if edge.evidence_chunk_id and edge.evidence_chunk_id in self.chunk_map:
                es = max(visited_nodes.get(edge.source, 0.0), visited_nodes.get(edge.target, 0.0))
                chunk_scores[edge.evidence_chunk_id] = max(
                    chunk_scores.get(edge.evidence_chunk_id, 0.0), es * edge.weight
                )
        for nid, nscore in visited_nodes.items():
            node = self.nodes[nid]
            for cid in node.source_chunks:
                if cid in self.chunk_map:
                    chunk_scores[cid] = max(chunk_scores.get(cid, 0.0), nscore * 0.85)

        results: list[Scored] = []

        # 1. Synthesize a concise Graph Context Summary Chunk (only when seeds actually match)
        chain_lines = [
            f"- {e.source} --[{e.relation}]--> {e.target} ({e.source_doc or 'kg'})"
            for e in traversed_edges[:10]
        ]
        if chain_lines and seeds:
            seed_labels = ", ".join(self.nodes[s].label for s, _ in seeds if s in self.nodes)
            prefix = f"Knowledge Graph {hops}-hop neighborhood for [{seed_labels}]: "
            chosen: list[str] = []
            cur_len = len(prefix)
            for line in chain_lines:
                add_len = len(line) + (2 if chosen else 0)
                if cur_len + add_len > 880:
                    break
                chosen.append(line)
                cur_len += add_len
            graph_text = prefix + "; ".join(chosen) + "."
            top_seed_score = max((sc for _, sc in seeds), default=0.5)
            graph_summary_score = round(min(0.82, max(0.35, float(top_seed_score) * 0.80)), 4)
            results.append(
                Scored(
                    chunk=Chunk(
                        id=f"graph::subgraph::{seeds[0][0]}",
                        text=graph_text,
                        source="knowledge_graph",
                        chunk_index=0,
                    ),
                    score=graph_summary_score,
                    components={
                        "graph": graph_summary_score,
                        "dense": 0.0,
                        "bm25": 0.0,
                        "hybrid": graph_summary_score,
                    },
                )
            )

        # 2. Add top supporting source chunks
        ranked_cids = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        for cid, gscore in ranked_cids:
            results.append(
                Scored(
                    chunk=self.chunk_map[cid],
                    score=round(float(gscore), 4),
                    components={
                        "graph": round(float(gscore), 4),
                        "dense": 0.0,
                        "bm25": 0.0,
                        "hybrid": round(float(gscore), 4),
                    },
                )
            )

        visited_nodes_ordered = [
            self.nodes[nid]
            for nid in sorted(visited_nodes, key=lambda x: -visited_nodes[x])
            if nid in self.nodes
        ]
        comm_ids_hit = sorted({n.community_id for n in visited_nodes_ordered if n.community_id > 0})
        communities_hit = [c for c in self.communities if c["community_id"] in comm_ids_hit]
        god_nodes_hit = [
            {"id": n.id, "label": n.label, "degree": n.degree}
            for n in visited_nodes_ordered
            if n.is_god_node
        ]

        subgraph = {
            "seed_entities": [s for s, _ in seeds],
            "nodes": [n.model_dump() for n in visited_nodes_ordered],
            "edges": [e.model_dump() for e in traversed_edges],
            "communities_hit": communities_hit,
            "god_nodes_hit": god_nodes_hit,
        }
        return results[: max(k, 1)], subgraph

    def _collect_doc_meta(
        self, contexts: list[Scored] | None = None
    ) -> dict[str, dict[str, str]]:
        """Collect clean title/publication/published/url metadata per document source."""
        meta_by_src: dict[str, dict[str, str]] = {}

        def _ingest_chunk(chunk: Chunk) -> None:
            src = chunk.source
            if not src or src == "knowledge_graph":
                return
            cmeta = chunk.metadata or {}
            existing = meta_by_src.setdefault(
                src,
                {
                    "source": src,
                    "title": humanize_source_title(src),
                    "publication": "",
                    "published": "",
                    "url": "",
                },
            )
            if cmeta.get("title"):
                existing["title"] = str(cmeta["title"])
            if cmeta.get("publication"):
                existing["publication"] = str(cmeta["publication"])
            if cmeta.get("published"):
                existing["published"] = str(cmeta["published"])
            if cmeta.get("url"):
                existing["url"] = str(cmeta["url"])

        for chunk in self.chunk_map.values():
            _ingest_chunk(chunk)
        if contexts:
            for sc in contexts:
                _ingest_chunk(sc.chunk)
        for node in self.nodes.values():
            for src in node.sources:
                if src and src != "knowledge_graph" and src not in meta_by_src:
                    meta_by_src[src] = {
                        "source": src,
                        "title": humanize_source_title(src),
                        "publication": "",
                        "published": "",
                        "url": "",
                    }
        return meta_by_src

    def build_cross_doc_map(
        self,
        query: str = "",
        contexts: list[Scored] | None = None,
        answer_text: str = "",
    ) -> CrossDocMap:
        """Build a structured Cross-Document Map (bridge entities, doc links, diagram, text)."""
        doc_meta = self._collect_doc_meta(contexts)
        total_docs = len(doc_meta)
        if total_docs == 0 and not self.nodes:
            return CrossDocMap()

        active_sources: list[str] = []
        if contexts:
            for sc in contexts:
                src = sc.chunk.source
                if src and src != "knowledge_graph" and src not in active_sources:
                    active_sources.append(src)
                if len(active_sources) >= 8:
                    break
        if len(active_sources) < 2:
            for src in doc_meta:
                if src not in active_sources:
                    active_sources.append(src)
                if len(active_sources) >= 12:
                    break

        active_set = set(active_sources)
        q_low = query.lower()
        q_tokens = content_token_set(query) if query else set()

        def _query_hit(node: GraphNode) -> bool:
            if not q_low:
                return False
            if node.label.lower() in q_low or node.id in q_low:
                return True
            if q_tokens:
                ntoks = content_token_set(node.label)
                return bool(ntoks and (q_tokens & ntoks))
            return False

        bridge_candidates: list[tuple[bool, int, int, int, BridgeEntity]] = []
        for node in self.nodes.values():
            doc_srcs = [s for s in node.sources if s in active_set]
            if len(doc_srcs) < 2:
                continue
            doc_srcs_sorted = sorted(
                doc_srcs,
                key=lambda s: (active_sources.index(s) if s in active_sources else 999, s),
            )
            be = BridgeEntity(
                id=node.id,
                label=node.label,
                entity_type=node.entity_type,
                documents=[doc_meta[s]["title"] for s in doc_srcs_sorted if s in doc_meta],
                sources=doc_srcs_sorted,
                doc_count=len(doc_srcs_sorted),
                mention_count=max(1, len(node.source_chunks)),
            )
            bridge_candidates.append(
                (_query_hit(node), be.doc_count, be.mention_count, node.degree, be)
            )

        bridge_candidates.sort(key=lambda item: (-int(item[0]), -item[1], -item[2], -item[3], item[4].label))
        bridge_entities = [item[4] for item in bridge_candidates[:10]]

        # Build pairwise DocumentLinks
        doc_links: list[DocumentLink] = []
        for i in range(len(active_sources)):
            for j in range(i + 1, len(active_sources)):
                src_a = active_sources[i]
                src_b = active_sources[j]
                shared = [
                    be.label
                    for be in bridge_entities
                    if src_a in be.sources and src_b in be.sources
                ]
                if not shared:
                    continue
                ma = doc_meta.get(src_a, {"title": humanize_source_title(src_a), "publication": ""})
                mb = doc_meta.get(src_b, {"title": humanize_source_title(src_b), "publication": ""})
                pub_a = ma.get("publication", "")
                pub_b = mb.get("publication", "")
                a_desc = f"{ma['title']} ({pub_a})" if pub_a else ma["title"]
                b_desc = f"{mb['title']} ({pub_b})" if pub_b else mb["title"]
                shared_str = ", ".join(shared[:4]) + ("..." if len(shared) > 4 else "")
                doc_links.append(
                    DocumentLink(
                        doc_a=ma["title"],
                        doc_b=mb["title"],
                        source_a=src_a,
                        source_b=src_b,
                        pub_a=pub_a,
                        pub_b=pub_b,
                        shared_entities=shared,
                        summary=f"Shared entities ({shared_str}) link {a_desc} with {b_desc}.",
                    )
                )

        doc_links.sort(key=lambda lnk: -len(lnk.shared_entities))
        doc_links = doc_links[:12]

        linked_sources: list[str] = []
        for lnk in doc_links:
            if lnk.source_a not in linked_sources:
                linked_sources.append(lnk.source_a)
            if lnk.source_b not in linked_sources:
                linked_sources.append(lnk.source_b)
        if not linked_sources:
            linked_sources = active_sources[:6]
        linked_docs_count = len({s for lnk in doc_links for s in (lnk.source_a, lnk.source_b)})

        # Plain-English text_summary
        text_summary: list[str] = []
        if bridge_entities and doc_links:
            top_be_str = ", ".join(
                f"{be.label} ({be.doc_count} docs)" for be in bridge_entities[:4]
            )
            text_summary.append(
                f"Connected {linked_docs_count} documents via {len(bridge_entities)} shared bridge "
                f"entities, led by {top_be_str}."
            )
            for lnk in doc_links[:3]:
                text_summary.append(lnk.summary)
        elif active_sources:
            text_summary.append(
                f"Analyzed {len(active_sources)} document(s); no multi-document bridge entities "
                "connected these passages."
            )

        # Build 4-column flow diagram (query -> bridge entities -> linked docs -> answer)
        def _safe_mmd(txt: str, limit: int = 44) -> str:
            s = re.sub(r'["\[\]\(\)\n\r]+', " ", txt).strip()
            return (s[: limit - 3] + "...") if len(s) > limit else s

        diagram_nodes: list[dict[str, Any]] = []
        diagram_edges: list[dict[str, Any]] = []

        q_label = query.strip() or "Corpus Knowledge Map"
        diagram_nodes.append(
            {
                "id": "query",
                "type": "query",
                "label": (q_label[:60] + "...") if len(q_label) > 60 else q_label,
                "col": 0,
            }
        )

        top_diagram_entities = bridge_entities[:6]
        for be in top_diagram_entities:
            diagram_nodes.append(
                {
                    "id": f"ent:{be.id}",
                    "type": "entity",
                    "label": be.label,
                    "entity_type": be.entity_type,
                    "doc_count": be.doc_count,
                    "col": 1,
                }
            )
            diagram_edges.append(
                {"source": "query", "target": f"ent:{be.id}", "label": "bridges"}
            )

        top_diagram_docs = linked_sources[:6]
        doc_id_by_src: dict[str, str] = {}
        for idx, src in enumerate(top_diagram_docs):
            dmeta = doc_meta.get(src, {"title": humanize_source_title(src), "publication": "", "published": ""})
            did = f"doc:{idx}"
            doc_id_by_src[src] = did
            diagram_nodes.append(
                {
                    "id": did,
                    "type": "document",
                    "label": dmeta["title"],
                    "source": src,
                    "publication": dmeta.get("publication", ""),
                    "published": dmeta.get("published", ""),
                    "col": 2,
                }
            )

        if top_diagram_entities:
            for be in top_diagram_entities:
                for src in be.sources:
                    if src in doc_id_by_src:
                        diagram_edges.append(
                            {
                                "source": f"ent:{be.id}",
                                "target": doc_id_by_src[src],
                                "label": "in",
                            }
                        )
        else:
            for did in doc_id_by_src.values():
                diagram_edges.append({"source": "query", "target": did, "label": "retrieves"})

        ans_snippet = answer_text.strip() or "Synthesized Cross-Document Answer"
        diagram_nodes.append(
            {
                "id": "answer",
                "type": "answer",
                "label": "Grounded Answer",
                "snippet": (ans_snippet[:80] + "...") if len(ans_snippet) > 80 else ans_snippet,
                "col": 3,
            }
        )
        for did in doc_id_by_src.values():
            diagram_edges.append({"source": did, "target": "answer", "label": "supports"})

        # Build Mermaid flowchart LR
        mmd_lines = ["flowchart LR"]
        mmd_lines.append(f'  Q["{_safe_mmd(q_label, 42)}"]')
        ent_mmd_ids: dict[str, str] = {}
        for idx, be in enumerate(top_diagram_entities):
            eid = f"E{idx}"
            ent_mmd_ids[f"ent:{be.id}"] = eid
            mmd_lines.append(f'  {eid}(["{_safe_mmd(be.label, 30)} ({be.doc_count} docs)"])')
            mmd_lines.append(f"  Q --> {eid}")

        doc_mmd_ids: dict[str, str] = {}
        for idx, src in enumerate(top_diagram_docs):
            did_key = doc_id_by_src[src]
            d_mmd = f"D{idx}"
            doc_mmd_ids[did_key] = d_mmd
            title = doc_meta.get(src, {}).get("title") or humanize_source_title(src)
            mmd_lines.append(f'  {d_mmd}["{_safe_mmd(title, 38)}"]')

        mmd_lines.append('  A["Grounded Answer"]')
        if top_diagram_entities:
            for be in top_diagram_entities:
                eid = ent_mmd_ids[f"ent:{be.id}"]
                for src in be.sources:
                    if src in doc_id_by_src:
                        mmd_lines.append(f"  {eid} --> {doc_mmd_ids[doc_id_by_src[src]]}")
        else:
            for d_mmd in doc_mmd_ids.values():
                mmd_lines.append(f"  Q --> {d_mmd}")

        for d_mmd in doc_mmd_ids.values():
            mmd_lines.append(f"  {d_mmd} --> A")

        return CrossDocMap(
            total_docs_in_corpus=total_docs,
            linked_docs_count=linked_docs_count,
            bridge_entities=bridge_entities,
            doc_links=doc_links,
            text_summary=text_summary,
            diagram_nodes=diagram_nodes,
            diagram_edges=diagram_edges,
            mermaid="\n".join(mmd_lines),
        )

    def to_payload(self, query: str | None = None, hops: int = 2) -> dict[str, Any]:
        """Return full Graphify graph + analytics + optional query-highlighted subgraph."""
        highlighted: dict[str, Any] = {
            "seed_entities": [],
            "nodes": [],
            "edges": [],
            "communities_hit": [],
            "god_nodes_hit": [],
        }
        retrieved_contexts: list[Scored] | None = None
        if query and query.strip():
            retrieved_contexts, highlighted = self.retrieve(query, k=6, hops=hops)

        cross_doc_map = self.build_cross_doc_map(
            query=query or "",
            contexts=retrieved_contexts,
        ).model_dump()

        return {
            "nodes": [n.model_dump() for n in self.nodes.values()],
            "edges": [e.model_dump() for e in self.edges],
            "communities": self.communities,
            "god_nodes": self.god_nodes,
            "surprising_connections": self.surprising_connections,
            "suggested_questions": self.suggested_questions,
            "stats": {
                "node_count": len(self.nodes),
                "edge_count": len(self.edges),
                "community_count": len(self.communities),
                "god_node_count": len(self.god_nodes),
                "engine": "graphify",
            },
            "highlighted": highlighted,
            "cross_doc_map": cross_doc_map,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "nodes": [n.model_dump() for n in self.nodes.values()],
            "edges": [e.model_dump() for e in self.edges],
            "chunks": [c.model_dump() for c in self.chunk_map.values()],
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        self.clear()
        for nd in data.get("nodes", []):
            node = GraphNode(**nd)
            self.nodes[node.id] = node
        for ed in data.get("edges", []):
            edge = GraphEdge(**ed)
            self.edges.append(edge)
            self._edge_keys.add((edge.source, edge.target, edge.relation))
        for ch in data.get("chunks", []):
            chunk = Chunk(**ch)
            self.chunk_map[chunk.id] = chunk
        self._recompute_communities()
