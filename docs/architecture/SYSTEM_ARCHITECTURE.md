# NexusRAG Platform — Enterprise System Architecture Specification

## Architectural Overview

NexusRAG is a supervised multi-agent Retrieval-Augmented Generation (RAG) platform governed by an enterprise-grade perimeter and output security layer powered by **NVIDIA NeMo Guardrails**.

```mermaid
flowchart LR
    %% ── 1. PRESENTATION ──────────────────────────────
    subgraph S1 ["1. Client & Presentation"]
        direction TB
        UI["🖥️ Streamlit Web App / API Client<br/>• Real-Time Token Streaming<br/>• Role: admin | legal | planner | public<br/>• Target Document Scope Selector"]
        Facade["⚡ ChatService Facade<br/>• Ingestion & Session Coordinator<br/>• Primary LLM: Gemini Flash Lite<br/>• Failover: Groq LPU"]
        UI --> Facade
    end

    %% ── 2. NEMO INPUT GUARDRAILS ─────────────────────
    subgraph S2 ["2. NeMo Input Guardrails"]
        direction TB
        RBAC["🛡️ RBAC Clearance Rail (rbac.co)<br/>• Queries SQLite Registry<br/>• Department Isolation (403 Intercept)"]
        PII_In["🔒 Sensitive PII Scrub (actions.py)<br/>• Masks SSN, Cards, Phone, Email"]
        Colang["📜 Colang Policies (general & topical.co)<br/>• In-Memory Vector Flow Match<br/>• Blocks Jailbreaks, DAN, Off-Topic"]
        Judge["🧠 Fast LLM Judge (Groq Llama-3.3-70B)<br/>• Evaluates Disguised Adversarial Prompts"]

        RBAC --> PII_In --> Colang --> Judge
    end

    %% ── 3. MULTI-AGENT CORE ──────────────────────────
    subgraph S3 ["3. LangGraph Multi-Agent Core"]
        direction TB
        Planner["🎯 Planner Agent<br/>Query Decomposition & Routing"]
        
        subgraph Agents ["Specialist Execution"]
            Research["🔍 Research Agent<br/>Dense + BM25 Search"]
            Table["📊 Table Analyst<br/>Pandas Math Sandbox"]
            Writer["✍️ Writer Agent<br/>Grounded Synthesis [S1]"]
        end

        CiteVal["🔍 Citation Verifier & Repair<br/>Sentence Span Attribution Audit"]
        
        Planner --> Agents --> CiteVal
    end

    %% ── 4. KNOWLEDGE SUBSYSTEM ───────────────────────
    subgraph S4 ["4. Knowledge & Retrieval"]
        direction TB
        Chroma[("🗄️ ChromaDB Store<br/>• BAAI/bge-small-en-v1.5<br/>• Pre-retrieval Role Filter")]
        SQLite[("💾 SQLite Database<br/>• Document Clearance Registry<br/>• BM25 Sparse Index")]
        Rerank["⚡ Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2 (RRF)"]

        Chroma <--> Rerank <--> SQLite
    end

    %% ── 5. NEMO OUTPUT RAILS ─────────────────────────
    subgraph S5 ["5. NeMo Output Rails"]
        direction TB
        FactCheck["⚖️ Fact-Checking Rail<br/>self_check_facts vs Context"]
        PII_Out["🔒 Output PII Sanitizer<br/>Masks Leaked Raw Text PII"]
        Legal["📜 Compliance Notice<br/>Statutory Legal Disclaimer"]

        FactCheck --> PII_Out --> Legal
    end

    %% ── TERMINALS ─────────────────────────────────────
    Blocked["🚫 Request Refused<br/>(403 Forbidden / Policy Deflection)"]
    SafeDelivery(["✅ Verified Safe Response<br/>Streamed to User"]):::successStyle

    %% ── PIPELINE FLOWS ────────────────────────────────
    Facade --> S2
    S2 -- "Unauthorized / Malicious" --> Blocked
    S2 -- "Safe & Cleared" --> S3
    Research <--> S4
    S3 --> S5
    S5 --> SafeDelivery

    %% ── STYLING ───────────────────────────────────────
    classDef successStyle fill:#e0f2f1,stroke:#00796b,stroke-width:2.5px,color:#004d40,font-weight:bold;
    classDef default fill:#1e293b,stroke:#334155,color:#f8fafc;
```

---

## Interactive Viewer & High-Resolution Export
To view the custom high-definition dark-mode architecture blueprint and download it as **Vector SVG** or **2x Retina PNG**, open [`SYSTEM_ARCHITECTURE.html`](./SYSTEM_ARCHITECTURE.html) directly in your browser.
