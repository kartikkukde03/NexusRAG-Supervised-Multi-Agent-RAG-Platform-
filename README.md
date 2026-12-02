# NexusRAG — Supervised Multi-Agent RAG Platform

> **Decoupled FastAPI + LangGraph multi-agent RAG platform featuring NVIDIA NeMo Guardrails & SQL-level RBAC, hybrid `pgvector`/ChromaDB + BM25 + CrossEncoder retrieval, Section-Aware Map-Reduce summarization, deterministic `Decimal` table math, and self-healing citations.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE_Gateway-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Workspace_UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![NeMo Guardrails](https://img.shields.io/badge/NeMo-Guardrails_%26_RBAC-76B900?logo=nvidia&logoColor=white)](https://github.com/NVIDIA/NeMo-Guardrails)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector_+_TSVector-336791?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Supabase](https://img.shields.io/badge/Supabase-Postgres-3ECF8E?logo=supabase&logoColor=white)](https://supabase.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange)](https://www.trychroma.com/)
[![Live Cloud MVP](https://img.shields.io/badge/Live_Demo-nexusrag--ai.streamlit.app-2563EB?logo=streamlit&logoColor=white)](https://nexusrag-ai.streamlit.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## How the System Works

NexusRAG orchestrates **tool-isolated agents** over a shared `WorkflowState` inside a bounded **LangGraph `StateGraph`**. Instead of open-ended ReAct loops or single-prompt RAG, each request flows through deterministic guards, hybrid search, specialist execution, and a cyclic citation repair loop:

1. **API & Streaming Gateway (`backend/api/`):** FastAPI serves REST + SSE endpoints (`/api/v1/chat/stream`, `/api/v1/documents/ingest/async`, `/api/v1/documents/jobs/{job_id}`) behind a pure ASGI middleware (`X-Request-ID`, session/IP sliding-window rate limiter) and optional `X-API-Secret` auth.
2. **Guardrails & Pre-Retrieval RBAC (`NeMoGuardrailService` + `AccessControlGuardrail`):** Deflects prompt injections and off-topic requests (NVIDIA NeMo Colang + regex/semantic checks), masks PII, and enforces role clearance (`admin`, `legal`, `hr`, `medical`, `planner`, `public`) inside SQL/Chroma queries *before* chunks reach an LLM.
3. **Query Planning & Routing (`PlannerAgent`):** Classifies intent (`full_doc`, `section`, `standard`) and resolves multi-turn pronouns using `MemorySaver` session history (`session_id`).
4. **Hybrid Retrieval + Reranking (`ResearchAgent` + `EvidenceSufficiencyAnalyst`):**
   - **PostgreSQL / Supabase (`STORAGE_BACKEND=supabase`):** `pgvector` HNSW cosine/L2 search + `tsvector` GIN full-text search fused via Reciprocal Rank Fusion (`RRF_K`) + single-query neighbor chunk expansion (`chunk_index ± 1`). Uses 8-page streaming PDF ingestion (`ingest_pdf_batched`) and `ThreadedConnectionPool`.
   - **Local Chroma (`STORAGE_BACKEND=chroma`):** ChromaDB (`BAAI/bge-small-en-v1.5`) + SQLite FTS5 BM25 + RRF + `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking.
5. **Specialist Execution & Citation Self-Repair:**
   - **`DocumentSummaryAgent`:** Digests 100% of chunks in 100–400+ page PDFs via parallel clustered Map-Reduce and caches briefings in PostgreSQL (`document_summaries`) or SQLite.
   - **`TableAgent`:** Runs deterministic Python `Decimal` / `Fraction` math (`sum`, `average`, `min`, `max`, `count`) and cell lookups on extracted Markdown tables.
   - **`WriterAgent` & `CitationAgent`:** Streams `[S1]`-grounded answers and runs a bounded **`citation_validator ↔ citation_repair`** loop (with verbatim excerpt fallback).
6. **High-Availability LLM & Cost Telemetry:** Uses Gemini (`gemini-flash-lite-latest`) with automatic **60s Groq (`openai/gpt-oss-120b`) failover** on `429` limits, plus `ContextVar`-isolated token, latency, and USD/INR cost tracking (`CostService`).

```mermaid
flowchart TD
    UI["Streamlit Workspace / Client"] --> API["FastAPI SSE Gateway\nASGI Rate Limiter · Async PDF Jobs"]
    API --> G["1. Guardrails & RBAC\nNeMo Colang · PII Mask · Role Filter"]
    G -->|Blocked| End([END])
    G -->|Passed| P["2. PlannerAgent\nIntent Routing & Pronoun Rewrite"]
    P --> R["3. Retrieval & Summary\n• Full Doc ➔ Map-Reduce (SummaryAgent)\n• Query ➔ Hybrid RRF + CrossEncoder (ResearchAgent)"]
    R --> D{"Route by Evidence"}
    D -->|No chunks| NE["No Evidence Handler"] --> End
    D -->|Weak evidence| EA["EvidenceSufficiencyAnalyst\nBounded Expansion"] --> D
    D -->|Table math| T["4A. TableAgent\nDecimal / Fraction Math"] --> End
    D -->|Narrative| W["4B. WriterAgent\nSSE Synthesis with [S1]"] --> V["5. CitationAgent\nVerify [S1] Tags"]
    V -->|Invalid & repairs < 1| Rep["Citation Repair Loop"] --> V
    V -->|Valid / Max Repairs| End
    R -.-> DB[("PostgreSQL (pgvector + GIN + Summaries)\nor ChromaDB + SQLite FTS5")]
```

---

## Agent & Framework Stack

| Layer | Technology / Module | Responsibility |
| :--- | :--- | :--- |
| **Frontend UI** | **Streamlit** (`frontend/streamlit/app.py`) | Light document workspace with tabbed `Answer / Sources / Pipeline & Cost`, RBAC switcher, quick actions, and `.md` export. |
| **API Layer** | **FastAPI** + Pure ASGI Middleware | REST, SSE token streaming, async chunked uploads, `ThreadedConnectionPool`. |
| **Orchestration** | **LangGraph** (`StateGraph` + `MemorySaver`) | Bounded conditional routing, `WorkflowState` blackboard, cyclic citation repair. |
| **Agents & Tools** | `Planner`, `Research`, `Summary`, `Table`, `Writer`, `Citation` | Isolated tool contracts (`research_tools`, `table_tools`, `citation_tools`). |
| **Guardrails** | **NVIDIA NeMo Guardrails** + SQL RBAC | `config.yml`, `general.co`, `rbac.co`, `topical.co`, PII redaction, injection defense. |
| **Vector & FTS** | **PostgreSQL (`pgvector` + `tsvector`)** / **ChromaDB + FTS5** | Swappable via `VectorStorePort` (`STORAGE_BACKEND=supabase` or `chroma`). |
| **Embeddings & Rerank** | `BAAI/bge-small-en-v1.5` / Gemini `384d` + `ms-marco-MiniLM-L-6-v2` | Local SentenceTransformers + CrossEncoder or low-RAM Gemini API embeddings. |
| **LLMs & FinOps** | Gemini Flash Lite + Groq Fallback (`CostService`) | Auto 60s `429` failover + per-query USD/INR token & compute telemetry. |

---

## Project Folder Structure

```text
rag_chatbot_multiagent/
├── backend/
│   ├── api/
│   │   ├── app.py                      # FastAPI REST + SSE routes & background ingest queue
│   │   ├── dependencies.py             # ChatService DI & X-API-Secret / X-User-Role auth
│   │   ├── middleware.py               # Pure ASGI X-Request-ID & sliding-window rate limiter
│   │   └── schemas.py                  # Pydantic request/response models
│   ├── config/guardrails/              # NeMo Colang rails (.co, config.yml) & RBAC actions.py
│   ├── src/
│   │   ├── agents/                     # Planner, Research, Summary, Table, Writer, Citation + contracts.py
│   │   │   └── tools/                  # research_tools.py, table_tools.py, citation_tools.py
│   │   ├── core/ports.py               # Protocol interfaces (VectorStorePort, GuardrailPort, RBACRegistryPort)
│   │   ├── guardrails/nemo_guardrail.py# NeMo + fallback guardrails & AccessControlGuardrail
│   │   ├── orchestration/graph.py      # LangGraph StateGraph wiring & MemorySaver checkpoints
│   │   ├── retrieval/                  # postgres_vectorstore.py, chroma_vectorstore.py, hybrid_search.py,
│   │   │                               # data_loader.py (PyMuPDF streaming/tables), embeddings.py
│   │   ├── services/                   # postgres_db.py, table_service.py, citation_service.py, cost_service.py
│   │   ├── chat_service.py             # Stateless service facade, SSE streamer & 60s Groq fallback
│   │   └── config.py                   # Pydantic Settings (env-driven switches)
│   ├── Dockerfile                      # Full backend image (pre-bakes BGE + CrossEncoder models)
│   ├── requirements.txt                # Full dependencies (Chroma, PyTorch, SentenceTransformers, NeMo)
│   └── requirements-lite.txt           # Lightweight cloud dependencies (Gemini embeddings + pgvector)
├── frontend/
│   ├── streamlit/
│   │   ├── .streamlit/config.toml      # Light theme & upload size config
│   │   ├── app.py                      # Streamlit UI workspace
│   │   ├── client.py                   # HttpBackendClient (SSE + polling) & LocalBackendClient
│   │   └── Dockerfile
│   └── web/                            # Future Next.js / React client target
├── docs/
│   ├── architecture/                   # SVG/PNG diagrams & SYSTEM_ARCHITECTURE.md
│   └── DEPLOY_FREE_STACK.md            # Supabase + Render Free + Streamlit Cloud setup
├── tests/                              # Pytest suite (agents, RBAC, NeMo, tables, API, Postgres)
├── docker-compose.yml                  # Orchestrates nexusrag-api (:8000) + nexusrag-streamlit (:8501)
├── render.yaml                         # Render Free blueprint (used by live-lite branch)
├── .env.example                        # Environment variable template
└── pyproject.toml
```

---

## Clone, Configure & Run

### 1. Clone the Repository
```bash
git clone https://github.com/kartikkukde03/NexusRAG-Supervised-Multi-Agent-RAG-Platform-.git
cd NexusRAG-Supervised-Multi-Agent-RAG-Platform-
```

### 2. Configure API Keys & Database (`.env`)
Copy `.env.example` to `.env` in the repository root and fill in your credentials:

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

Edit **`.env`** with your keys and storage choice:
```env
# 1. LLM API Keys (Gemini required; Groq used for fallback + NeMo Colang LLM rails)
GEMINI_API_KEY=your_google_ai_studio_key
GROQ_API_KEY=your_groq_api_key

# 2. Storage Backend:
#    - "chroma"   = zero-setup local ChromaDB + SQLite FTS5 (persisted in ./data)
#    - "supabase" = PostgreSQL + pgvector (paste your Postgres/Supabase Session Pooler URI below)
STORAGE_BACKEND=chroma
DATABASE_URL=postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require

# 3. Embeddings & Full Feature Flags (main defaults)
EMBEDDING_PROVIDER=local          # "local" (BAAI/bge-small-en-v1.5) or "gemini" (API 384-dim)
ENABLE_RERANKER=true              # CrossEncoder reranking
ENABLE_NEMO_GUARDRAILS=true       # NVIDIA NeMo Colang guardrails
ENABLE_SEMANTIC_GUARDRAIL=true    # LLM semantic intent check
ENABLE_EVIDENCE_ANALYST=true      # Secondary retrieval sufficiency expansion

# 4. Optional API Gateway Auth
API_AUTH_SECRET=
```

> **Using PostgreSQL / Supabase?** Set `STORAGE_BACKEND=supabase`, paste your Postgres URI into `DATABASE_URL` (special password characters like `@` or `#` are auto-escaped), and enable `CREATE EXTENSION IF NOT EXISTS vector;` once in your Postgres/Supabase SQL Editor. Tables (`document_chunks`, `document_clearance_registry`, `document_summaries`) are created automatically on startup.

---

### 3. Run with Docker Compose (Recommended — Full Stack)
Builds and starts both `nexusrag-api` (`http://localhost:8000`, Swagger UI at `/docs`) and `nexusrag-streamlit` (`http://localhost:8501`) with pre-baked embedding/reranker models and `./data` persistence:

```bash
docker compose up --build
```

---

### 4. Or Run Locally Without Docker
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1        # Linux/macOS: source venv/bin/activate

# Install full dependencies (or use backend/requirements-lite.txt for Gemini + Supabase only)
pip install -r backend/requirements.txt -r frontend/streamlit/requirements.txt
```

Start the FastAPI backend and Streamlit workspace in two terminals:
```bash
# Terminal 1 (from backend/)
cd backend
uvicorn api.app:app --host 0.0.0.0 --port 8000

# Terminal 2 (from repo root)
streamlit run frontend/streamlit/app.py
```
*(Or run `streamlit run frontend/streamlit/app.py` alone — `LocalBackendClient` runs the engine in-process if FastAPI isn't started.)*

---

### 5. Run Tests & Hosted Cloud MVP Note
```bash
pytest tests/ -v
```

- **Hosted Live Demo ([nexusrag-ai.streamlit.app](https://nexusrag-ai.streamlit.app)):** Deployed from the [`live-lite`](../../tree/live-lite) branch (`v1.0-lite`) on Render Free (512 MB RAM) + Supabase `pgvector` + Streamlit Community Cloud (`requirements-lite.txt`, Gemini API embeddings). Run **`main`** via Docker Compose or locally for 100–400+ page PDFs, local CrossEncoder reranking, RBAC UI controls, and NVIDIA NeMo Guardrails. See [`docs/DEPLOY_FREE_STACK.md`](docs/DEPLOY_FREE_STACK.md).

---

## License

Licensed under the [MIT License](LICENSE).
