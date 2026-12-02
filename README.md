# NexusRAG — Supervised Multi-Agent RAG Platform

> **A production-oriented, supervised multi-agent Retrieval-Augmented Generation (RAG) platform built with FastAPI, LangGraph, PostgreSQL (`pgvector`) / ChromaDB, Section-Aware Hierarchical Map-Reduce, deterministic `Decimal` table math, SQL-level RBAC guardrails, and zero-hallucination page citations.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE_Gateway-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Document_Workspace-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent_Orchestration-1C3C3C?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![NeMo Guardrails](https://img.shields.io/badge/NeMo-Guardrails_%26_RBAC-76B900?logo=nvidia&logoColor=white)](https://github.com/NVIDIA/NeMo-Guardrails)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector_+_TSVector-336791?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Supabase](https://img.shields.io/badge/Supabase-Managed_Postgres-3ECF8E?logo=supabase&logoColor=white)](https://supabase.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Local_Vector_Store-orange)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Cloud MVP](https://img.shields.io/badge/Live_Demo-nexusrag--ai.streamlit.app-2563EB?logo=streamlit&logoColor=white)](https://nexusrag-ai.streamlit.app)

---

## Overview

**NexusRAG** is a decoupled multi-agent RAG platform engineered to answer complex analytical questions and synthesize executive briefings over large multi-page documents (such as municipal bylaws, regulatory codes, technical BRDs, and data-heavy PDFs).

Instead of relying on a single monolithic prompt—which suffers from citation drift, retrieval blindness on whole-document questions, and arithmetic hallucinations—**NexusRAG** orchestrates **specialized, tool-isolated agents** through a **bounded, supervised LangGraph state machine** reading and mutating a typed shared blackboard state (**`WorkflowState`**).

### Why a Bounded Multi-Agent Graph?
In production RAG, unconstrained ReAct loops add unpredictable latency, burn API quotas, and risk arithmetic errors. NexusRAG deliberately implements a **supervised multi-agent state machine**:
- **Role & Tool Isolation:** Each specialist (`PlannerAgent`, `ResearchAgent`, `TableAgent`, `DocumentSummaryAgent`, `WriterAgent`, `CitationAgent`, and optional `EvidenceSufficiencyAnalyst`) owns dedicated tools (`research_tools`, `table_tools`, `citation_tools`) and a strict contract.
- **Conditional Branching:** Execution dynamically routes based on guardrails (`planner` vs early `end`), intent (`full_doc` map-reduce, `section`, `standard`), and retrieved evidence (`no_evidence`, `table_analyst`, `evidence_analyst`, `answer_writer`).
- **Cyclic Self-Healing Loop:** `CitationAgent` audits every generated draft against retrieved source IDs (`[S1]`, `[S2]`) and triggers a bounded **`citation_validator` ↔ `citation_repair`** feedback loop (with verbatim excerpt fallback) to prevent ungrounded claims.
- **Deterministic Computation Offloading:** Tabular math is routed away from LLM guessing into exact Python `Decimal` / `Fraction` execution.

---

## Key Architectural Capabilities

### 1. Supervised Multi-Agent Orchestration (LangGraph)
* **Guardrails, NeMo Colang & Pre-Retrieval RBAC (`NeMoGuardrailService` + `AccessControlGuardrail`)**: Enforces prompt-injection deflection, PII masking, topical/domain Colang rails (`backend/config/guardrails/`), optional semantic checks, and SQL-level role-based document clearance *before* chunks reach an LLM.
* **`PlannerAgent`**: Decouples incoming queries into structured execution plans. Uses syntactic and semantic intent detection to route queries (`full_doc`, `section`, or `standard`), and resolves follow-up pronouns (*"What about for residential buildings?"*) using conversational history.
* **`ResearchAgent` (+ `EvidenceSufficiencyAnalyst`)**: Coordinates hybrid dense vector + sparse full-text search (PostgreSQL `pgvector` + `tsvector` GIN or ChromaDB + SQLite FTS5) with Reciprocal Rank Fusion (RRF), neighbor chunk expansion, and optional CrossEncoder reranking / secondary query expansion.
* **`DocumentSummaryAgent`**: Solves the "Lost in the Middle" problem for large documents using **Section-Aware Hierarchical Map-Reduce** to digest 100% of document chunks and persist cached summaries in Postgres (`document_summaries`) or SQLite.
* **`TableAgent`**: Extracts structured Markdown tables during PyMuPDF ingestion and executes deterministic Python `Decimal` / `Fraction` arithmetic (`sum`, `average`, `min`, `max`, `count`) and cell lookups with **0% LLM math guesswork**.
* **`WriterAgent`**: Drafts strictly grounded answers with token-by-token SSE streaming and explicit citation brackets (`[S1]`, `[S2]`).
* **`CitationAgent`**: Audits drafts against retrieved chunks and executes a bounded **self-healing repair loop** (`repair_count < 1`) with verbatim excerpt fallback to prevent citation hallucinations.

---

### 2. Whole-Document Summarization (Hierarchical Map-Reduce)
Standard Top-K RAG only retrieves 5–10 chunks (<2% of a large PDF). NexusRAG handles whole-document synthesis cleanly:
1. **Deterministic Partitioning:** Algorithmic clustering (0-LLM) partitions 100% of document chunks into 3–4 chronological macro volume clusters.
2. **Concurrent Map Phase:** Runs parallel LLM workers using Python's `ThreadPoolExecutor` (propagating `contextvars` for thread-safe token accounting) to distill each volume into a micro-digest.
3. **Executive Reduce Phase:** Synthesizes the volume digests into a structured 5-part Executive Briefing.
4. **Rate-Limit Safe:** Capping clusters to 3–4 keeps API calls well within Google Gemini's **15 Requests-Per-Minute (RPM)** free tier limit.
5. **Persistent Caching:** Computed summaries are cached in-memory and persisted in **PostgreSQL (`document_summaries`)** / SQLite for instant zero-token repeat lookups.

---

### 3. 3-Tier Memory & Storage Architecture (`VectorStorePort`)
Memory is partitioned across three layers to guarantee session isolation and swappable storage backends via [ports.py](backend/src/core/ports.py):
* **Tier 1: In-Flight Blackboard State (`WorkflowState`)** — Typed state dictionary passed between LangGraph nodes during a single request turn.
* **Tier 2: Conversational Memory (`MemorySaver`)** — Session-isolated thread persistence keyed strictly by `session_id` to resolve multi-turn follow-ups without cross-user data bleeding.
* **Tier 3: Permanent Knowledge Base (Dual Adapter via `STORAGE_BACKEND`)**
  * **PostgreSQL / Supabase Mode (`STORAGE_BACKEND=supabase`)**: Stores 384-dim vectors in **`pgvector`** (HNSW index), **`tsvector` GIN** full-text search columns, persistent **`document_summaries`**, and **`document_clearance_registry`** RBAC metadata—accessed through a stale-socket-safe `ThreadedConnectionPool` ([postgres_db.py](backend/src/services/postgres_db.py)).
  * **Local Chroma Mode (`STORAGE_BACKEND=chroma`)**: On-disk ChromaDB dense collections (`BAAI/bge-small-en-v1.5` / `all-MiniLM-L6-v2`) paired with SQLite FTS5 BM25 indices.

---

### 4. Hybrid Retrieval, Neighbor Expansion & Streaming Ingestion
* **Dense Semantic Search:** HNSW cosine/L2 vector search via PostgreSQL `pgvector` (using Gemini `gemini-embedding-001` 384-dim API embeddings in Lite Mode or local SentenceTransformers) or ChromaDB.
* **Sparse Lexical Search:** Exact keyword, statutory clause, and identifier matching via PostgreSQL `websearch_to_tsquery` + `ts_rank_cd` (`GIN` index) or SQLite FTS5 (BM25).
* **Reciprocal Rank Fusion (RRF) & Neighbor Expansion:** Fuses dense and sparse candidate ranks (`RRF_K`) and fetches adjacent (`chunk_index ± 1`) chunks in a single SQL query so multi-paragraph rules aren't cut off.
* **Cross-Encoder Reranker (Configurable):** Optional candidate rescoring via `cross-encoder/ms-marco-MiniLM-L-6-v2` (`ENABLE_RERANKER=true`).
* **Low-Memory Streaming PDF Ingestion:** Streams PDF extraction (`PyMuPDF`), chunking, embedding (outside Postgres transactions), and batch inserts in 8-page windows (`ingest_pdf_batched`) with `pymupdf.TOOLS.store_shrink` + `gc.collect()` so multi-page PDFs stay within 512 MB containers.

---

### 5. FastAPI Gateway, Guardrails, FinOps Cost Telemetry & Dual LLM Failover
* **Decoupled FastAPI + SSE Gateway ([app.py](backend/api/app.py)):** Versioned REST & Server-Sent Events (`/api/v1/chat`, `/api/v1/chat/stream`, `/api/v1/documents`, `/api/v1/documents/ingest/async`, `/api/v1/documents/jobs/{job_id}`, `/health`, `/ready`), pure ASGI `RequestContextMiddleware` (`X-Request-ID`, session/IP sliding-window rate limiting), and serialized background ingestion (`Semaphore(1)`).
* **Pre-Retrieval RBAC, NeMo Guardrails & Content Sanitization:** Combines NVIDIA NeMo Colang flows (`general.co`, `rbac.co`, `topical.co`), regex/semantic prompt-injection checks, PII masking, and `classification = ANY(...)` filters in SQL/Chroma before evidence enters an LLM prompt.
* **Runtime Resource Profiles (Full vs. Cloud MVP):** Ships with full local capabilities (`backend/requirements.txt`: NeMo Guardrails, local SentenceTransformers, CrossEncoder reranker, ChromaDB) alongside environment flags (`ENABLE_NEMO_GUARDRAILS`, `ENABLE_RERANKER`, `EMBEDDING_PROVIDER=gemini`, `backend/requirements-lite.txt`) to run the hosted cloud MVP cleanly within free-tier 512 MB RAM limits.
* **High-Availability Dual LLM Router ([chat_service.py](backend/src/chat_service.py)):** Uses Google Gemini (`gemini-flash-lite-latest`) as primary LLM and automatically fails over to Groq (`openai/gpt-oss-120b`) for a **60-second cooldown** if Gemini returns HTTP `429 RESOURCE_EXHAUSTED`.
* **FinOps Token & Cost Telemetry ([cost_service.py](backend/src/services/cost_service.py)):** Tracks prompt/completion tokens, LLM + compute costs in **USD & INR**, and request latency per query using thread-safe `contextvars`.
* **Light Interactive Workspace UI ([app.py](frontend/streamlit/app.py)):** Warm light-mode Streamlit workspace with tabbed responses (`Answer` | `Sources` | `Pipeline & Cost`), 1-click document actions, follow-up chips, async upload status polling, and Markdown session export.

---

## System Architecture Flow

```mermaid
flowchart TD
    Client["Frontend Workspace\n(Streamlit / Next.js)"] --> API["FastAPI Gateway\nPure ASGI Middleware · Rate Limiter · SSE · Async Jobs"]
    API --> Guardrails["1. Guardrails & RBAC\nInjection check · PII mask · Clearance role"]

    Guardrails -->|Blocked| End([END])
    Guardrails -->|Passed| Planner["2. PlannerAgent\nIntent routing & pronoun rewriting"]

    Planner --> Retrieval["3. Retrieval & Summary Dispatcher\n• Full Doc ➔ SummaryAgent (Map-Reduce + Postgres Cache)\n• Query ➔ ResearchAgent (pgvector/Chroma + FTS RRF)"]

    Retrieval --> Decision{"Evidence & Intent?"}
    Decision -->|No chunks found| NoEvidence["4A. No Evidence Handler\nHonest abstention response"]
    Decision -->|Optional critic enabled| Analyst["EvidenceSufficiencyAnalyst\nBounded secondary query expansion"]
    Analyst --> Decision
    Decision -->|Tabular math| TableAgent["4B. TableAgent\nExact Decimal / Fraction calculation"]
    Decision -->|Narrative text| WriterAgent["4C. WriterAgent\nSSE grounded synthesis with [S1] tags"]

    WriterAgent --> Validator["5. CitationAgent (Validator)\nAudit every [S1] tag against retrieved chunks"]
    Validator --> ValidCitations{"Citations Valid?"}
    ValidCitations -->|Broken & repair_count < 1| Repair["6. Citation Repair Loop\nSelf-healing rewrite"]
    Repair --> Validator
    ValidCitations -->|Valid or Max Repairs| End
    NoEvidence --> End
    TableAgent --> End

    Retrieval -.-> DB[("Supabase PostgreSQL (pgvector + GIN + Summaries)\nor Local ChromaDB + SQLite")]
```

> **Architecture Diagrams & Specs:**
> - [`docs/architecture/supervised-multi-agent-rag-guardrails.svg`](docs/architecture/supervised-multi-agent-rag-guardrails.svg) (Vector diagram)
> - [`docs/architecture/SYSTEM_ARCHITECTURE.md`](docs/architecture/SYSTEM_ARCHITECTURE.md) & [`docs/architecture/architecture_plan.md`](docs/architecture/architecture_plan.md)
> - [`docs/DEPLOY_FREE_STACK.md`](docs/DEPLOY_FREE_STACK.md) (Supabase + Render Free + Streamlit Cloud deployment guide)

---

## Agent Tool Registry

Every agent operates with isolated tools and deterministic service boundaries:

| Agent | Dedicated Tools & Routines | Operational Task |
| :--- | :--- | :--- |
| **`PlannerAgent`** | `plan()`, `reformulate_query()`, `plan_with_llm()` | Syntactic regex & semantic routing (`full_doc`, `section`, `standard`) and multi-turn pronoun resolution. |
| **`ResearchAgent`** | `search_documents()`, `get_page_range()`, `get_section()`, `get_document_outline()` | Hybrid search (`pgvector`+`tsvector` or ChromaDB+BM25, RRF, neighbor expansion, optional CrossEncoder) and `EvidenceSufficiencyAnalyst`. |
| **`DocumentSummaryAgent`** | `partition_chunks()`, `map_cluster()`, `reduce_digests()` | Section-Aware Hierarchical Map-Reduce with parallel thread execution and Postgres/SQLite summary caching. |
| **`TableAgent`** | `calculate_table_aggregation()`, `lookup_table_cell()` | Exact `Decimal` / `Fraction` arithmetic (`sum`, `average`, `min`, `max`, `count`) and cell lookups. |
| **`WriterAgent`** | `build_context_and_evidence()`, `write_answer_stream()` | Numbered source context preparation and token-by-token streaming synthesis. |
| **`CitationAgent`** | `verify_citations()`, `repair_citations()`, `format_source_references()`, `extract_cited_fallback()` | Citation normalization, bounded self-healing repair loop, and verbatim excerpt fallback. |

---

## Project Structure

```text
rag_chatbot_multiagent/
├── backend/
│   ├── api/
│   │   ├── app.py                     # FastAPI REST + SSE gateway & async PDF job endpoints
│   │   ├── dependencies.py            # Singleton ChatService DI & RBAC/API-secret checks
│   │   ├── middleware.py              # Pure ASGI middleware (X-Request-ID & rate limiter)
│   │   └── schemas.py                 # Pydantic request/response contracts
│   ├── config/
│   │   └── guardrails/                # RBAC clearance manager & NeMo Colang rails
│   ├── src/
│   │   ├── agents/                    # Decoupled agent specialists & contracts.py
│   │   │   └── tools/                 # research_tools.py, table_tools.py, citation_tools.py
│   │   ├── core/
│   │   │   └── ports.py               # Protocol interfaces (VectorStorePort, GuardrailPort, RBACRegistryPort)
│   │   ├── guardrails/                # NeMoGuardrailService & AccessControlGuardrail
│   │   ├── orchestration/
│   │   │   └── graph.py               # LangGraph StateGraph, conditional routing, repair loop
│   │   ├── retrieval/
│   │   │   ├── postgres_vectorstore.py # Supabase/Postgres pgvector + tsvector RRF + batched PDF ingestion
│   │   │   ├── chroma_vectorstore.py  # Local ChromaDB collection adapter
│   │   │   ├── hybrid_search.py       # Local BM25 + Dense RRF fusion & CrossEncoder reranker
│   │   │   ├── data_loader.py         # PyMuPDF streaming page/table extractor & multi-format loaders
│   │   │   └── embeddings.py          # GeminiEmbeddingModel (384-dim) & SentenceTransformer pipelines
│   │   ├── services/
│   │   │   ├── postgres_db.py         # URI password encoder & ThreadedConnectionPool manager
│   │   │   ├── table_service.py       # Deterministic Decimal/Fraction tabular math engine
│   │   │   ├── citation_service.py    # Citation normalization, validation, and excerpt fallback
│   │   │   └── cost_service.py        # ContextVar token, USD/INR cost, & latency accounting
│   │   ├── chat_service.py            # Stateless pipeline facade, SSE streaming, 60s Groq fallback
│   │   └── config.py                  # Pydantic Settings (storage, embedding, rate limits, guardrails)
│   ├── requirements.txt               # Full backend dependencies (local embeddings, reranker, NeMo)
│   ├── requirements-lite.txt          # Lightweight cloud dependencies (Gemini embeddings + pgvector)
│   └── Dockerfile
├── frontend/
│   ├── streamlit/
│   │   ├── .streamlit/config.toml     # Warm light workspace theme
│   │   ├── app.py                     # Interactive Streamlit workspace (tabbed answers, sources, export)
│   │   ├── client.py                  # HttpBackendClient (SSE + async polling) & LocalBackendClient
│   │   └── requirements.txt
│   └── web/                           # Next.js / React frontend target documentation
├── docs/
│   ├── architecture/                  # Architecture diagrams & specifications
│   └── DEPLOY_FREE_STACK.md           # Supabase + Render Free + Streamlit Cloud setup guide
├── tests/                             # Automated Pytest unit & integration suite
├── docker-compose.yml                 # Local multi-container API + UI orchestration
├── render.yaml                        # Render Free web service blueprint
├── pyproject.toml                     # Pytest & project configuration
└── README.md
```

---

## Getting Started

### 1. Prerequisites
* Python 3.10, 3.11, or 3.12
* Git
* A [Google AI Studio API Key](https://aistudio.google.com/) and/or [Groq API Key](https://console.groq.com/)
* *(Optional for cloud persistence)* A free [Supabase](https://supabase.com/) PostgreSQL database with `pgvector` enabled

### 2. Clone and Setup Environment
```bash
git clone https://github.com/kartikkukde03/NexusRAG-Supervised-Multi-Agent-RAG-Platform-.git
cd NexusRAG-Supervised-Multi-Agent-RAG-Platform-

# On Windows (PowerShell):
python -m venv venv
.\venv\Scripts\Activate.ps1

# On Linux / macOS:
python3 -m venv venv
source venv/bin/activate

# Full local mode (ChromaDB + local embeddings + reranker):
pip install -r backend/requirements.txt -r frontend/streamlit/requirements.txt

# OR Lite / Supabase mode (no local PyTorch):
pip install -r backend/requirements-lite.txt -r frontend/streamlit/requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env`:
```env
# LLM Providers
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here

# Storage Backend: "chroma" (zero-setup local container) or "supabase" (PostgreSQL + pgvector)
STORAGE_BACKEND=chroma
# DATABASE_URL=postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres

# Embeddings: "local" (SentenceTransformers, pre-baked in Docker) or "gemini" (384-dim API embeddings)
EMBEDDING_PROVIDER=local

# Full Multi-Agent, Reranker & NeMo Guardrails (enable for full local/container stack)
ENABLE_RERANKER=true
ENABLE_NEMO_GUARDRAILS=true
ENABLE_EVIDENCE_ANALYST=true
```

### 4. Launch the Application

**Option A — Full Containerized Stack (Recommended for Full Features — Docker Compose):**
Runs both isolated services defined in [`docker-compose.yml`](docker-compose.yml):
- **`nexusrag-api` (`http://localhost:8000`):** FastAPI + LangGraph backend built from [`backend/Dockerfile`](backend/Dockerfile) with `backend/requirements.txt`, pre-baked `BAAI/bge-small-en-v1.5` & `cross-encoder/ms-marco-MiniLM-L-6-v2` models, NeMo Guardrails support, and persistent `./data:/app/data` storage (Swagger UI at `http://localhost:8000/docs`, health check at `/health`).
- **`nexusrag-streamlit` (`http://localhost:8501`):** Light workspace frontend built from [`frontend/streamlit/Dockerfile`](frontend/streamlit/Dockerfile) wired to `API_BASE_URL=http://api:8000` (`USE_API_BACKEND=true`).

```bash
docker compose up --build
```

**Option B — Local Python (Decoupled FastAPI Backend + Streamlit Workspace):**
```bash
# Terminal 1: Start FastAPI Gateway (from backend/)
cd backend
uvicorn api.app:app --host 0.0.0.0 --port 8000

# Terminal 2: Start Streamlit Workspace (from repo root)
streamlit run frontend/streamlit/app.py
```

**Option C — Standalone Local Embedded Mode (Streamlit launches `LocalBackendClient` automatically if API is stopped):**
```bash
streamlit run frontend/streamlit/app.py
```

* **Upload:** Ingest PDF or DOCX files via the sidebar (`Upload & Index Document`).
* **Summarization:** Ask *"What is this document about?"* or click **Summarize full document** to trigger Hierarchical Map-Reduce + Postgres caching.
* **Table Questions:** Ask mathematical questions on tables (e.g., *"What is the total sum of water requirements across all zones?"*) to trigger deterministic `Decimal` execution.
* **Interactive Evidence & Telemetry:** Switch between **Answer**, **Sources**, and **Pipeline & Cost** tabs under any reply, or export the session as Markdown.

### 5. Hosted Cloud MVP (`live-lite` Branch)
- **Live Demo:** [https://nexusrag-ai.streamlit.app](https://nexusrag-ai.streamlit.app)

To provide a zero-cost, always-accessible live demo URL without hitting paid compute tiers, the hosted MVP deploys from the [`live-lite`](../../tree/live-lite) branch (tagged `v1.0-lite`) on **Render Free (512 MB RAM)** + **Supabase (`pgvector`)** + **Streamlit Community Cloud** using [`render.yaml`](render.yaml) and `backend/requirements-lite.txt` (`EMBEDDING_PROVIDER=gemini`, `ENABLE_RERANKER=false`, `ENABLE_NEMO_GUARDRAILS=false`). Run **`main`** locally or via Docker Compose (`Option A`) to showcase the full-scale engine (100–400+ page PDFs, local CrossEncoder reranking, and NVIDIA NeMo Guardrails). See [`docs/DEPLOY_FREE_STACK.md`](docs/DEPLOY_FREE_STACK.md) for cloud deployment details.

---

## Running Automated Tests

Run the test suite with Pytest:
```bash
pytest tests/ -v
```

Automated unit and integration tests cover:
- PostgreSQL `pgvector` + `tsvector` hybrid search, URI encoding, Lite Mode imports, and multi-page streaming batch ingestion (`test_postgres_adapter.py`).
- FastAPI REST endpoints, SSE streaming, pure ASGI rate limiting, async background job polling, and thread-safe stateless concurrency (`test_api_and_decoupling.py`).
- Guardrails, PII masking, and RBAC document clearance isolation (`test_guardrails_and_rbac.py`).
- Intent routing, multi-session isolation, adaptive Map-Reduce scaling, bounded citation repair loops, and deterministic table math (`test_page_aware_ingestion.py`, `test_hierarchical_summary.py`, `test_retrieval_quality_benchmark.py`, `test_session_isolation_and_agent_eval.py`, `test_cost_tracker.py`).

---

## Technical Specifications Summary

| Component | Engine / Technology | Purpose |
| :--- | :--- | :--- |
| **API Gateway** | **FastAPI** + Pure ASGI Middleware | REST & SSE token streaming, async job queue, rate limiting. |
| **Orchestrator** | **LangGraph** (`StateGraph`) | Bounded supervised multi-agent workflow with cyclic citation repair. |
| **Guardrails & RBAC** | **NVIDIA NeMo Guardrails** + Colang + SQL RBAC | Prompt-injection deflection, PII masking, topical rails, clearance filters. |
| **State Contract** | **`WorkflowState`** (`TypedDict`) | Typed blackboard decoupling all specialized agents and tools. |
| **Session Memory** | **`MemorySaver`** | Session-isolated multi-turn conversation checkpointer. |
| **Cloud Vector & FTS** | **PostgreSQL (`pgvector` + `tsvector` GIN)** | HNSW dense search, full-text ranking, cached summaries & RBAC registry. |
| **Local Vector & BM25** | **ChromaDB + SQLite FTS5** | Zero-external-DB local dense + lexical persistence. |
| **Embeddings** | Gemini `gemini-embedding-001` (384d) / `all-MiniLM-L6-v2` | Swappable API or local 384-dimensional semantic vectors. |
| **Reranker** | `ms-marco-MiniLM-L-6-v2` | Optional local cross-encoder candidate rescoring. |
| **Primary LLM** | Google Gemini Flash Lite | High-speed streaming synthesis with 1M context window. |
| **Fallback LLM** | Groq (`openai/gpt-oss-120b`) | Automatic 60s cooldown failover on HTTP `429` rate limits. |
| **Tabular Math** | Python `Decimal` / `Fraction` | 100% deterministic arithmetic and cell lookups on extracted tables. |
| **Cost Telemetry** | `CostService` + `ContextVar` | Thread-safe per-query token, latency, and USD/INR cost tracking. |

---

## License

This project is licensed under the [MIT License](LICENSE).
