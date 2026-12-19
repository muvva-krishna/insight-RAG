# InsightRAG — LangGraph Agentic GraphRAG & Interactive Knowledge Graph Workbench

> **A production-grade, multi-turn Agentic GraphRAG platform built for Forward-Deployed Engineering (FDE):** powered by a **9-checkpoint LangGraph `StateGraph`**, **Dual-Tier Context Memory (`SqliteSaver` + Semantic Episodic Recall)**, **Prompt Refinement**, **Hybrid Retrieval (BM25 + Dense) with RRF**, **Graphify Knowledge Graph Traversal**, **Calibrated CRAG Hop-2**, **Live SSE Streaming**, **Input/Output Guardrails**, and a **Reproducible Evaluation Gate**.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Railway-0B0D0E?logo=railway&logoColor=white)](https://insight-rag-production.up.railway.app)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1C3C3C.svg)](https://www.langchain.com/langgraph)
[![Tests](https://img.shields.io/badge/pytest-46%20passed-brightgreen.svg)](tests/)
[![Linter](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

### Live Deployment
- **Web Workbench:** **[https://insight-rag-production.up.railway.app](https://insight-rag-production.up.railway.app)**
- **Interactive Swagger API Docs:** [https://insight-rag-production.up.railway.app/docs](https://insight-rag-production.up.railway.app/docs)
- **Standalone Graphify Explorer:** [https://insight-rag-production.up.railway.app/graph/html](https://insight-rag-production.up.railway.app/graph/html)

*(Deployed on Railway with `gpt-6-luna`, persistent SQLite LangGraph checkpoints, live token-by-token SSE streaming, and the curated **AegisCloud SRE & Incident Blast-Radius** multi-hop dataset pre-loaded.)*

---

## Workbench Preview

### 1. Multi-Document Synthesis & Cross-Doc Flow Diagram
*Structured technical breakdown + cross-document reasoning trail with inline `[n]` citations and an auto-generated `Query → Bridge Entities → Linked Documents → Answer` SVG flow diagram.*

<p align="center">
  <img src="docs/assets/workbench_synthesis_flow.png" alt="InsightRAG Deep Synthesis and Flow Diagram" width="760" />
</p>

### 2. Interactive Knowledge Graph (`graphifyy`) & Text Mapping
*Powered by **`graphifyy`** (NetworkX + Leiden community clustering) and a high-DPI interactive force-directed Graph Network Browser (`Chat` · `Split` · `Graph Network`), paired with a plain-English **Text Mapping** view.*

<p align="center">
  <img src="docs/assets/workbench_graph.png" alt="InsightRAG Interactive Knowledge Graph" width="760" />
</p>

<p align="center">
  <img src="docs/assets/workbench_text_mapping.png" alt="InsightRAG Cross-Document Text Mapping" width="760" />
</p>

---

## System Architecture (9-Checkpoint LangGraph `StateGraph`)

Every query flows through one stateful, checkpointed, live-streamed LangGraph network:

```mermaid
flowchart LR
    Q[User Query] --> G1{1. guardrail_in<br/>Prompt Injection}
    G1 -- blocked --> FIN[9. finalize<br/>Block & Flag]
    G1 -- safe --> MEM[2. load_memory<br/>Thread Window + Episodic Recall]
    MEM --> CTX[3. contextualize_route<br/>Coreference + Adaptive Router]
    CTX --> REF[4. refine_query<br/>Rewrite + Sub-Queries + HyDE]
    REF --> RET[5. retrieve_hop1<br/>BM25+Dense + Graphify KG + RRF]
    RET --> GRD{6. grade_evidence<br/>Calibrated CRAG}
    GRD -- expand --> HOP2[7. corrective_hop2<br/>Entity-Bridge Expansion]
    HOP2 --> SYN[8. synthesize_guard_out<br/>SSE Stream + Citations + PII Redact]
    GRD -- sufficient --> SYN
    SYN --> FIN2[9. finalize<br/>Cross-Doc Map + Episode Commit]
```

---

## Core Engineering Highlights

| Component | What It Solves | Implementation |
| :--- | :--- | :--- |
| **LangGraph Stateful Checkpoints** | Auditable, resumable orchestration & live SSE streaming | [`rag/langgraph_engine.py`](rag/langgraph_engine.py) compiles a 9-node `StateGraph` with `SqliteSaver` (WAL mode) / `InMemorySaver`, checkpoint inspection (`/threads/{id}/checkpoints`), and SSE streaming (`/chat/stream`). |
| **Dual-Tier Context Memory** | Multi-turn follow-ups (`"it"`, `"that"`) & cross-turn recall | [`rag/memory.py`](rag/memory.py) tracks a rolling message window, active entities, rolling summaries, and hybrid semantic episodic recall (`0.50` dense cosine + `0.30` lexical + `0.20` entity overlap). Commits episodes **only** for grounded, non-blocked, non-refused answers. |
| **Prompt Refiner → Retrieval** | Vocabulary mismatch & compound queries | [`rag/refiner.py`](rag/refiner.py) rewrites queries, expands domain terms, generates sub-queries & HyDE passages, and feeds them directly into retrieval. |
| **Per-Subquery Reranking + RRF + Diversity** | Multi-part queries losing secondary sub-questions to one verbose doc | [`rag/langgraph_engine.py`](rag/langgraph_engine.py) fuses per-subquery BM25+Dense and Graphify candidates with **Reciprocal Rank Fusion (RRF)** and enforces `max_per_source=2`. |
| **Graphify Knowledge Graph** | Cross-document entity & dependency mapping | [`rag/graph.py`](rag/graph.py) strips Markdown/bare URLs, filters CLI table noise & determiners, extracts CamelCase/infra components (`etcd`, `kubelet`, `ReplicaSet`), uses boundary-safe `match_entities`, caps BFS fan-out, and exposes ego-network inspection via `/graph/node/{id}`. |
| **Calibrated CRAG Hop-2 & Refusal Gate** | Query-drift poisoning & hallucinations | Grades passages (`relevant` / `ambiguous` / `irrelevant`), extracts Hop-2 bridge entities **only** from non-irrelevant chunks, and refuses pre-LLM when zero evidence exists. |
| **Minimalist Live UI & Dataset Dropdown** | Clean, interactive chat + graph exploration | [`app/static/index.html`](app/static/index.html) offers **Chat**, **Split**, and **Graph Network** views, live checkpoint pills, streaming Markdown with clickable `[n]` citations, **Conversations / Memory & Checkpoints** sidebar, Node Inspector drawer, and a **Dataset & File-Picker Dropdown**. |
| **Guardrails & Offline-First Eval Gate** | Prompt injections, PII leaks, and regressions | [`guardrails/injection.py`](guardrails/injection.py), [`guardrails/pii.py`](guardrails/pii.py), and [`eval_harness/gate.py`](eval_harness/gate.py) verify Recall@5, Faithfulness, and Guardrail F1 deterministically in CI. |

---

## Curated Multi-Hop Datasets (UI Dropdown)

Switch datasets — or check/uncheck individual files inside any folder — directly from the top-right **Dataset dropdown** (`GET /datasets`, `POST /ingest/dataset`):

| Dataset ID | Pack Name | Files | Best For |
| :--- | :--- | :---: | :--- |
| **`aegiscloud_sre`** *(default)* | **AegisCloud SRE & Incident Blast-Radius** | `8` | 2–3 hop blast-radius traversal (`redis-cluster-03 → session-token-svc → checkout-gateway-v2 → PCI-DSS-SLA-99.99 & RB-402`), HyDE symptom bridging (`TLS_AES_256_GCM_SHA384`, `3600s`, `RB-519`), multi-turn coreference, and PII redaction (`EMAIL`, `IP`). |
| **`tech_antitrust_briefings`** | **Big-Tech Antitrust & AI Regulatory Briefings** | `6` | Cross-publisher Named Entity bridging across `Reuters`, `The Verge`, `TechCrunch`, and `Bloomberg` (`Google`, `Apple`, `DOJ`, `FTC`, `Sherman Act`, `OpenAI`, `Nvidia`). |
| **`kubernetes_arch`** | **Kubernetes Cluster & Networking** | `10` | Official Kubernetes architecture docs (`kube-apiserver`, `etcd`, `kube-scheduler`, `kubelet`, `Ingress`, `Service`, `CoreDNS`, `NetworkPolicy`). |

---

## Quickstart (Local on Port `5687`)

### 1. Install with `uv`
```bash
git clone git@github.com:muvva-krishna/insight-RAG.git
cd insight-RAG
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,openai]"
```

### 2. Configure `.env` (Optional — runs 100% offline by default!)
Copy `.env.example` to `.env` to enable OpenAI or local Ollama / Sentence-Transformers:
```bash
cp .env.example .env
# Example for OpenAI + durable SQLite checkpoints + auto-loaded default dataset:
# LLM_BACKEND=openai
# OPENAI_API_KEY=sk-...
# OPENAI_MODEL=gpt-6-luna
# MEMORY_BACKEND=sqlite
# AUTO_LOAD_DATASET=aegiscloud_sre
```
*(Without `.env`, InsightRAG runs deterministically offline using `hash` embeddings, `lexical` reranking, and `stub` generation.)*

### 3. Launch the Unified Web Workbench (Port `5687`)
```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 5687
```
Open **`http://127.0.0.1:5687/`** in your browser:
* Pick any dataset folder (or specific files inside it) from the top-right **Dataset dropdown** and click **Load**.
* Or click **`Ingest`** to upload individual `.pdf` / `.md` / `.txt` / `.json` files or a full folder.
* Interactive Swagger API docs are available at **`http://127.0.0.1:5687/docs`**.

---

## Key API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/chat/stream` | SSE streaming LangGraph execution (`thread`, `checkpoint`, `token`, `complete`) |
| `POST` | `/chat` | Synchronous grounded RAG response with full `trace`, `cross_doc_map`, and memory metadata |
| `GET` / `POST` | `/datasets`, `/ingest/dataset` | Discover curated dataset folders and ingest full packs or selected files |
| `POST` | `/ingest/file`, `/ingest/text`, `/ingest/sample` | Upload files (`.pdf`/`.md`/`.txt`/`.json`), raw text, or bundled K8s docs |
| `GET` | `/graph`, `/graph/html`, `/graph/node/{id}` | Full/filtered graph payload, standalone Graphify HTML, and ego-network node inspector |
| `GET` / `POST` / `DELETE` | `/threads`, `/threads/{id}`, `/threads/{id}/checkpoints` | Multi-turn conversation threads and persisted LangGraph checkpoint history |
| `GET` | `/memory/search?q=...` | Hybrid semantic search over episodic Q&A memory |
| `GET` / `POST` | `/eval/report`, `/eval/run` | Automated retrieval ablation, answer quality, and guardrail evaluation |

---

## Verification, Tests & Evaluation Gate

```bash
# Run full unit + integration test suite (46 tests)
EMBEDDING_BACKEND=hash RERANK_BACKEND=lexical LLM_BACKEND=stub VECTOR_STORE=memory .venv/bin/pytest -q

# Run linter
.venv/bin/ruff check .

# Run offline CI evaluation gate (Recall@5, Faithfulness, Guardrail F1)
EMBEDDING_BACKEND=hash RERANK_BACKEND=lexical LLM_BACKEND=stub VECTOR_STORE=memory .venv/bin/python -m eval_harness.gate
```

**Verified Offline Benchmark (`eval_harness.gate`):**
* **Recall@5:** `0.917` (gate `>= 0.80`) · **Faithfulness:** `0.907` (gate `>= 0.80`)
* **Prompt-Injection F1:** `1.000` (gate `>= 0.90`) · **PII Redaction Accuracy:** `1.000` (gate `>= 0.80`)

---

## Project Structure

```text
insight-RAG/
├── app/
│   ├── main.py                      # FastAPI server (SSE chat, datasets, graph browser, threads, eval)
│   └── static/index.html            # Minimalist live-streaming Chat + Graph Network Browser UI
├── rag/
│   ├── langgraph_engine.py          # 9-checkpoint LangGraph StateGraph + RRF + CRAG Hop-2
│   ├── memory.py                    # Dual-tier memory (SqliteSaver/InMemorySaver + episodic recall)
│   ├── datasets.py                  # Dataset folder discovery & path-safe selective file ingest
│   ├── graph.py                     # Graphify Knowledge Graph + CrossDocMap + ego-network details
│   ├── agent.py                     # Compatibility facade delegating to LangGraphRAGEngine
│   ├── refiner.py                   # Query rewriting, sub-query expansion & HyDE
│   ├── router.py                    # Adaptive query router
│   ├── retrieve.py                  # Hybrid BM25 + Dense retrieval
│   ├── rerank.py                    # Cross-encoder / lexical reranking
│   ├── generate.py                  # Grounded synthesis, streaming callbacks & honest refusal path
│   └── providers/                   # Swappable LLM (with streaming), embedding & rerank backends
├── data/
│   ├── datasets/
│   │   ├── aegiscloud_sre/          # ★ 8-doc SRE blast-radius, mTLS, SLA, postmortem & runbook pack
│   │   └── tech_antitrust_briefings/# 6-doc cross-publisher antitrust & AI briefings pack
│   └── sample_docs/                 # 10-doc Kubernetes architecture & networking corpus
├── guardrails/                      # Prompt-injection detection & PII redaction
├── eval_harness/                    # Automated RAG ablation & CI quality gate
└── tests/                           # 46 automated tests (API, LangGraph, memory, streaming, KG, guardrails)
```
