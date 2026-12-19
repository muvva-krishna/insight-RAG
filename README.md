# InsightRAG — Unified Agentic GraphRAG & Cross-Document Intelligence Workbench

> **An end-to-end, production-patterned RAG system built for Forward-Deployed Engineering (FDE):** combines **Query Refinement**, **Hybrid Retrieval (BM25 + Dense)**, **Graphify Knowledge Graph Traversal**, **Per-Subquery Reranking**, **Corrective RAG (CRAG) Hop-2 Expansion**, **Input/Output Guardrails**, and a **Reproducible Evaluation Gate** in one unified workbench.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-40%20passed-brightgreen.svg)](tests/)
[![Linter](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Live Workbench Preview

### 1. Deep Multi-Document Synthesis & Cross-Doc Flow Diagram
*Structured technical breakdown + cross-document reasoning trail with inline `[n]` citations and an auto-generated `Query → Bridge Entities → Linked Documents → Answer` SVG flow diagram.*

<p align="center">
  <img src="docs/assets/workbench_synthesis_flow.png" alt="InsightRAG Deep Synthesis and Flow Diagram" width="760" />
</p>

### 2. Interactive Knowledge Graph (`graphifyy`) & Text Mapping
*Powered by **`graphifyy`** (NetworkX + Leiden community clustering) to map entities across multi-file technical corpora, paired with a plain-English **Text Mapping** view.*

<p align="center">
  <img src="docs/assets/workbench_graph.png" alt="InsightRAG Interactive Knowledge Graph" width="760" />
</p>

<p align="center">
  <img src="docs/assets/workbench_text_mapping.png" alt="InsightRAG Cross-Document Text Mapping" width="760" />
</p>

---

## System Architecture

Every query flows through one unified, inspectable pipeline rather than disconnected modes:

```mermaid
flowchart LR
    Q[User Query] --> G1{Input Guardrail<br/>Prompt Injection}
    G1 -- blocked --> BLK[Block & Flag]
    G1 -- safe --> REF[Prompt Refiner<br/>Rewrite + Sub-Queries + HyDE]
    REF --> RET[Unified Retrieval<br/>Per-Subquery BM25+Dense + Graphify KG]
    RET --> RR[Rerank + Doc Diversity Cap<br/>max 2 chunks/source]
    RR --> GRD{CRAG Evidence Grader<br/>Confidence & Hop-2}
    GRD -- expand --> HOP2[Hop-2 Entity-Bridge<br/>Graph + Vector Pass]
    HOP2 --> SYN[Grounded Synthesis<br/>Inline Citations + Refusal Path]
    GRD -- sufficient --> SYN
    SYN --> G2[Output PII Guardrail]
    G2 --> OUT[Answer + Cross-Doc Map<br/>Graph · Flow Diagram · Text]
```

---

## Core Engineering Highlights

| Component | What It Solves | Implementation |
| :--- | :--- | :--- |
| **Prompt Refiner → Retrieval** | Vocabulary mismatch & compound queries | [`rag/refiner.py`](rag/refiner.py) rewrites queries, expands domain terms, generates sub-queries & HyDE passages, and feeds them directly into retrieval. |
| **Per-Subquery Reranking + Diversity** | Multi-part queries losing secondary sub-questions to one verbose doc | [`rag/agent.py`](rag/agent.py) reranks each sub-query individually (`[:3]`), fuses with Graphify passages, and enforces `max_per_source=2`. |
| **Graphify Knowledge Graph** | Cross-document entity & dependency mapping | [`rag/graph.py`](rag/graph.py) integrates `graphifyy` (Leiden communities, 1–2 hop ego-network traversal, `/graph/html` explorer) + `CrossDocMap` (`bridge_entities`, `doc_links`, SVG & Mermaid flow). |
| **Corrective RAG (CRAG) Loop** | Low-confidence or partial Hop-1 retrieval | [`rag/agent.py`](rag/agent.py) grades retrieved passages (`relevant` / `ambiguous` / `irrelevant`) and triggers Hop-2 entity-bridge expansion. |
| **Guardrails & Honest Refusal** | Prompt injections, PII leaks, and hallucinations | [`guardrails/injection.py`](guardrails/injection.py), [`guardrails/pii.py`](guardrails/pii.py), and [`rag/generate.py`](rag/generate.py) block attacks, redact PII, and refuse when evidence is insufficient. |
| **Offline-First CI & Eval Gate** | Deterministic regression testing without API spend | [`eval_harness/harness.py`](eval_harness/harness.py) & [`eval_harness/gate.py`](eval_harness/gate.py) verify Recall@5, MRR, Faithfulness, and Guardrail F1 in CI. |

---

## Quickstart (Local in 30 Seconds)

### 1. Install with `uv`
```bash
git clone git@github.com:muvva-krishna/insight-RAG.git
cd insight-RAG
uv venv
uv pip install -e ".[dev,openai]"
```

### 2. Configure `.env` (Optional — runs 100% offline by default!)
Copy `.env.example` to `.env` to enable OpenAI or local Ollama / Sentence-Transformers:
```bash
cp .env.example .env
# Example for OpenAI:
# LLM_BACKEND=openai
# OPENAI_API_KEY=sk-...
# OPENAI_MODEL=gpt-4o-mini   # or your target model
```
*(Without `.env`, InsightRAG runs deterministically offline using `hash` embeddings, `lexical` reranking, and `stub` generation.)*

### 3. Launch the Unified Web Workbench
```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 5687
```
Open **`http://127.0.0.1:5687/`** in your browser:
* Click **`Load Sample Corpus`** to index the bundled 10-doc Kubernetes architecture & networking corpus (`data/sample_docs/`).
* Or click **`Ingest Docs`** to upload individual `.pdf` / `.md` / `.txt` / `.json` files or an **entire folder** (`Upload Full Folder`).
* Interactive Swagger API docs are available at **`http://127.0.0.1:5687/docs`**.

---

## Verification, Tests & Evaluation Gate

```bash
# Run full unit + integration test suite (40 tests)
.venv/bin/pytest -q

# Run linter
.venv/bin/ruff check .

# Run offline CI evaluation gate (Recall@5, Faithfulness, Guardrail F1)
LLM_BACKEND=stub .venv/bin/python -m eval_harness.gate
```

**Verified Offline Benchmark (`eval_harness/RESULTS.md`):**
* **Recall@5:** `0.917` (CI Gate: `1.000` on multi-hop ablation) · **MRR:** `0.927`
* **Faithfulness:** `0.895` · **Context Token Reduction from Reranking:** `58%`
* **Prompt-Injection F1:** `1.000` · **PII Redaction Accuracy:** `1.000`

---

## Project Structure

```text
insight-RAG/
├── app/
│   ├── main.py              # FastAPI server (/chat, /graph, /graph/html, /ingest/*, /eval/*)
│   └── static/index.html    # Unified single-file dark-mode Workbench UI
├── rag/
│   ├── agent.py             # Unified Agentic CRAG orchestrator & Hop-2 corrective loop
│   ├── graph.py             # Graphify Knowledge Graph + Cross-Document Mapping engine
│   ├── refiner.py           # Query rewriting, sub-query expansion & HyDE
│   ├── router.py            # Adaptive query router
│   ├── retrieve.py          # Hybrid BM25 + Dense retrieval
│   ├── rerank.py            # Cross-encoder / lexical reranking
│   ├── generate.py          # Grounded multi-doc synthesis with [n] citations & refusal path
│   └── providers/           # Swappable LLM, embedding, and rerank backends
├── guardrails/              # Prompt-injection detection & PII redaction
├── eval_harness/            # Automated RAG ablation & CI quality gate
├── data/sample_docs/        # Bundled 10-doc Kubernetes corpus + multi-hop presets
└── tests/                   # 40 automated tests (API, pipeline, Graphify, CRAG, guardrails)
```
