import os
import time
import datetime
import html
import uuid

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NexusRAG — Multi-Agent System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS: modern dark theme ─────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── App background ── */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #111827 50%, #0f172a 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(15, 15, 30, 0.95) !important;
    border-right: 1px solid rgba(99, 102, 241, 0.2) !important;
    backdrop-filter: blur(12px);
}

[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #c4b5fd !important;
}

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin: 0;
    padding: 0;
}

.app-subheader {
    color: #64748b;
    font-size: 0.9rem;
    margin-top: 4px;
    margin-bottom: 1.5rem;
}

/* ── Welcome card ── */
.welcome-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(139,92,246,0.08));
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 2rem auto;
    max-width: 600px;
}

.welcome-card h2 {
    color: #e2e8f0;
    font-size: 1.5rem;
    margin-bottom: 1rem;
}

.welcome-card p {
    color: #94a3b8;
    line-height: 1.6;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.5rem 0 !important;
}

/* User bubble */
[data-testid="stChatMessage"][data-testid*="user"],
.user-bubble {
    background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.1)) !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 18px 18px 4px 18px !important;
    padding: 1rem 1.2rem !important;
    margin-left: 2rem !important;
}

/* AI bubble */
[data-testid="stChatMessage"]:not([data-testid*="user"]) {
    background: rgba(30, 30, 50, 0.6) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 18px 18px 18px 4px !important;
    padding: 1rem 1.2rem !important;
    margin-right: 2rem !important;
    backdrop-filter: blur(8px);
}

/* ── Source chunk cards ── */
.source-card {
    background: rgba(20, 20, 40, 0.8);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-left: 3px solid #6366f1;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.82rem;
    color: #94a3b8;
    line-height: 1.5;
}

.source-card .source-num {
    color: #6366f1;
    font-weight: 600;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 4px;
}

/* ── Doc card in sidebar ── */
.doc-card {
    background: rgba(99, 102, 241, 0.08);
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 10px;
    padding: 0.6rem 0.9rem;
    margin: 0.3rem 0;
    font-size: 0.85rem;
    color: #c4b5fd;
    cursor: pointer;
}

.doc-card:hover {
    border-color: rgba(99, 102, 241, 0.5);
    background: rgba(99, 102, 241, 0.15);
}

/* ── Status badge ── */
.status-ready {
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-radius: 8px;
    padding: 0.5rem 0.8rem;
    color: #6ee7b7;
    font-size: 0.82rem;
}

.status-idle {
    background: rgba(100, 116, 139, 0.1);
    border: 1px solid rgba(100, 116, 139, 0.2);
    border-radius: 8px;
    padding: 0.5rem 0.8rem;
    color: #94a3b8;
    font-size: 0.82rem;
}

/* ── Divider ── */
hr {
    border-color: rgba(99, 102, 241, 0.15) !important;
}

/* ── Input box ── */
[data-testid="stChatInput"] {
    background: rgba(20, 20, 40, 0.9) !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
    border-radius: 14px !important;
    color: #e2e8f0 !important;
    backdrop-filter: blur(8px);
}

[data-testid="stChatInput"]:focus-within {
    border-color: rgba(99, 102, 241, 0.6) !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1) !important;
}

/* ── Buttons ── */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    color: white !important;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
}

/* ── Slider ── */
[data-testid="stSlider"] > div > div > div {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(20, 20, 40, 0.5) !important;
    border: 1px solid rgba(99, 102, 241, 0.15) !important;
    border-radius: 10px !important;
}

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: rgba(20, 20, 40, 0.8) !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

/* ── Toast/progress ── */
[data-testid="stProgress"] > div {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border-radius: 4px;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: rgba(20, 20, 40, 0.5) !important;
    border: 1.5px dashed rgba(99, 102, 241, 0.35) !important;
    border-radius: 12px !important;
}

/* ── Timestamp ── */
.msg-timestamp {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    font-size: 0.7rem;
    color: #475569;
    margin-top: 4px;
}

/* ── Cost badge ── */
.cost-badge {
    display: inline-flex;
    align-items: center;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 6px;
    padding: 2px 7px;
    color: #6ee7b7;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.2px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(99,102,241,0.5); }
</style>
""", unsafe_allow_html=True)


# ── Session-state init ─────────────────────────────────────────────────────────
defaults = {
    "chat_history": [],          # [(user, ai), ...]
    "messages": [],              # [{"role", "content", "sources", "time"}, ...]
    "doc_ready": False,
    "doc_name": "",
    "chunk_count": 0,
    "session_id": f"st_{uuid.uuid4().hex}",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Backend Client (cached across reruns; HTTP gateway or local adapter) ──────
@st.cache_resource(show_spinner="🔌 Connecting to NexusRAG backend…")
def get_backend_client():
    from client import resolve_backend_client
    return resolve_backend_client()


def ts():
    """Current time string for message timestamps."""
    return datetime.datetime.now().strftime("%H:%M")


def render_sources(sources: list) -> None:
    """Render retrieved source excerpts cleanly in an expander."""
    if not sources:
        return
    with st.expander(f"📎 {len(sources)} source chunk(s) used", expanded=False):
        for i, src in enumerate(sources, 1):
            content = src.get("content", "")
            preview = html.escape(content[:300] + "…" if len(content) > 300 else content)
            filename = html.escape(str(src.get("filename", st.session_state.doc_name or "Unknown file")))
            page_number = src.get("page_number")
            page_label = f"page {page_number}" if page_number is not None else "page not indexed"
            content_type = str(src.get("content_type", "text")).upper()
            type_badge = "📊 TABLE" if content_type == "TABLE" else "📄 TEXT"
            rerank_score = src.get("rerank_score")
            score_label = f" · score: {rerank_score:.2f}" if rerank_score is not None else ""
            st.markdown(f"""
            <div class="source-card">
                <div class="source-num">Source {i} · {type_badge} · {filename} · {page_label}{score_label}</div>
                {preview}
            </div>
            """, unsafe_allow_html=True)


def compute_session_totals(messages: list) -> tuple[int, float, float, int]:
    """Aggregate total queries, USD cost, INR cost, and tokens for the active session."""
    queries = 0
    total_usd = 0.0
    total_inr = 0.0
    total_tokens = 0
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("cost_info"), dict) and m["cost_info"]:
            c = m["cost_info"]
            queries += 1
            total_usd += float(c.get("total_cost_usd") or 0.0)
            total_inr += float(c.get("total_cost_inr") or 0.0)
            total_tokens += int(c.get("total_tokens") or 0)
    return queries, total_usd, total_inr, total_tokens


def render_trace(trace: dict, cost_info: dict, user_role: str) -> None:
    """Render the multi-agent execution trace and cost breakdown."""
    if not trace or not trace.get("steps"):
        return
    agent_labels = {
        "guardrails": "🛡️ Guardrails & RBAC",
        "planner": "🧠 Planner",
        "retrieval": "🔍 Retrieval",
        "evidence_analyst": "🔬 Evidence Analyst",
        "table_analyst": "📊 Table Analyst",
        "answer_writer": "✍️ Answer Writer",
        "citation_validator": "🛡️ Citation Validator",
        "citation_repair": "🔧 Citation Repair",
        "no_evidence": "⚠️ No Evidence",
    }
    steps_label = " ➔ ".join(agent_labels.get(s, s) for s in trace["steps"])
    with st.expander("🤖 Multi-Agent Execution Trace", expanded=False):
        st.markdown(f"**Agent Flow:** `{steps_label}`")
        details = trace.get("details", {})
        cost_meta = trace.get("cost") or cost_info
        if cost_meta:
            st.caption(
                f"💰 **Total Cost:** `{cost_meta.get('formatted_badge')}` | "
                f"🔤 **Tokens:** `{cost_meta.get('total_tokens', 0)}` "
                f"(In: `{cost_meta.get('prompt_tokens', 0)}`, Out: `{cost_meta.get('completion_tokens', 0)}`) | "
                f"⚡ **Latency:** `{cost_meta.get('latency_seconds', 0):.2f}s` "
                f"(Compute: `${cost_meta.get('compute_cost_usd', 0):.5f}`)"
            )
        if details.get("guardrails"):
            g = details["guardrails"]
            st.caption(f"🛡️ **Guardrails:** Status: `{g.get('status')}` | Role: `{user_role}` | PII Masked: `{g.get('pii_masked', False)}`")
        if details.get("planner"):
            p = details["planner"]
            st.caption(f"🎯 **Intent:** `{p.get('intent')}` | **Retrieval Query:** `{p.get('retrieval_query')}`")
        if details.get("retrieval"):
            r = details["retrieval"]
            retrieval_method = r.get("method", "Semantic Hybrid Search")
            st.caption(f"🔍 **Retrieval Strategy:** `{retrieval_method}` | **Evidence Chunks:** `{r.get('chunks_retrieved')}`")
        if details.get("evidence_analyst"):
            ea = details["evidence_analyst"]
            st.caption(f"🔬 **Expanded Query:** `{ea.get('expansion_query')}`")
        if details.get("table_analyst"):
            st.caption(f"📊 **Deterministic Result:** `{details['table_analyst'].get('output')}`")
        if details.get("citation_validator"):
            st.caption(f"🛡️ **Citation Status:** `{details['citation_validator'].get('status')}`")


def format_cost_tag(cost_info: dict, currency_mode: str = "Both ($ & ₹)") -> str:
    """Format cost and token badge to display beside messages."""
    if not cost_info or not isinstance(cost_info, dict):
        return ""

    usd_val = cost_info.get("formatted_usd", "$0.00000")
    inr_val = cost_info.get("formatted_inr", "₹0.00")
    tokens = cost_info.get("total_tokens", 0)
    latency = cost_info.get("latency_seconds", 0.0)

    if "USD" in currency_mode:
        label = usd_val
    elif "INR" in currency_mode:
        label = inr_val
    else:
        label = f"{usd_val} ({inr_val})"

    tok_str = f" · {tokens:,} tok" if tokens > 0 else ""
    lat_str = f" · ⚡{latency:.1f}s" if latency > 0 else ""
    return f'<span class="cost-badge" title="Query cost: LLM tokens + Server compute">💰 {label}{tok_str}{lat_str}</span>'


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # Logo / branding
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 0.5rem;">
        <div style="font-size:2rem;">🧠</div>
        <div style="color:#c4b5fd; font-weight:700; font-size:1.1rem; letter-spacing:0.5px;">NexusRAG</div>
        <div style="color:#475569; font-size:0.75rem;">Supervised Multi-Agent System</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Role Clearance Selector (RBAC) ─────────────────────────────────────────
    st.markdown("**🛡️ Active Role Clearance**")
    role_map = {
        "Public / Guest": "public",
        "Urban Planner": "planner",
        "HR Manager (HR Records)": "hr",
        "Medical Officer (Health Records)": "medical",
        "Legal Lead": "legal",
        "System Admin (All Access)": "admin",
    }
    selected_role_label = st.selectbox(
        "Select User Role",
        list(role_map.keys()),
        index=0,
        help="Enforces role-based clearance and department boundaries (Urban Planning, HR, Medical, Legal).",
        label_visibility="collapsed",
    )
    user_role = role_map[selected_role_label]

    st.divider()

    # ── Upload section ─────────────────────────────────────────────────────────
    st.markdown("**📂 Upload Document**")
    uploaded_file = st.file_uploader(
        label="PDF or DOCX",
        type=["pdf", "docx"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        clearance_options = {
            "🏙️ Urban Planning (Internal)": ("internal", "urban_planning"),
            "🔒 HR / Employment (Confidential)": ("confidential", "hr"),
            "🏥 Healthcare / Medical (Confidential)": ("confidential", "medical"),
            "⚖️ Legal & Regulatory (Internal)": ("internal", "legal"),
            "🌐 General Public (Public)": ("public", "general"),
        }
        selected_clearance = st.selectbox(
            "Clearance Tier & Department",
            list(clearance_options.keys()),
            index=0,
            help="Select the security clearance and department domain for this document.",
        )
        target_class, target_dept = clearance_options[selected_clearance]

        process_btn = st.button(
            "⚡ Process & Index",
            use_container_width=True,
            type="primary",
        )

        if process_btn:
            progress = st.progress(0, text="Uploading file…")
            try:
                client = get_backend_client()
                progress.progress(40, text="Chunking & indexing document…")
                upload_res = client.ingest_file(
                    file_bytes=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                    classification=target_class,
                    department=target_dept,
                    user_role=user_role,
                )
                chunk_count = upload_res.get("chunk_count", 0)

                progress.progress(100, text="Done!")
                time.sleep(0.3)
                progress.empty()

                st.session_state.doc_ready = False
                st.session_state.doc_name = ""
                st.session_state.chunk_count = 0
                st.session_state.chat_history = []
                st.session_state.messages = [{
                    "role": "assistant",
                    "content": (
                        f"✅ **{uploaded_file.name}** is indexed as `{target_dept.upper()} ({target_class.upper()})`!\n\n"
                        f"I've stored **{chunk_count} chunks** in ChromaDB. "
                        f"Access is restricted according to Role Clearance ({selected_clearance})."
                    ),
                    "sources": [],
                    "time": ts(),
                }]
                st.rerun()

            except Exception as e:
                progress.empty()
                st.error(f"❌ {e}")

    st.divider()

    # ── Stored documents filtered by Active Role ───────────────────────────────
    st.markdown(f"**🗂️ Stored Documents ({selected_role_label})**")
    try:
        client = get_backend_client()
        st.caption(client.mode_label)
        doc_records = client.list_documents(user_role=user_role)
    except Exception:
        doc_records = []

    stored = [rec["filename"] for rec in doc_records]

    if doc_records:
        if st.button(
            f"🔎 Search all {len(doc_records)} authorized documents",
            key="search_all_documents",
            use_container_width=True,
            type="primary" if not st.session_state.doc_ready else "secondary",
        ):
            st.session_state.doc_ready = False
            st.session_state.doc_name = ""
            st.session_state.chunk_count = 0
            st.session_state.chat_history = []
            st.session_state.messages = [{
                "role": "assistant",
                "content": f"🔎 Searching across all **{len(doc_records)} authorized documents** for `{selected_role_label}`.",
                "sources": [],
                "time": ts(),
            }]
            st.rerun()

        for rec in doc_records:
            fname = rec["filename"]
            count = rec.get("chunk_count", 0)
            is_active = fname == st.session_state.doc_name
            icon = "🟢" if is_active else "📄"
            dept_tag = rec.get("department", "general").replace("_", " ").title()
            if st.button(
                f"{icon} {fname} ({dept_tag})",
                key=f"doc_{fname}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.doc_ready = True
                st.session_state.doc_name = fname
                st.session_state.chunk_count = count
                st.session_state.chat_history = []
                st.session_state.messages = [{
                    "role": "assistant",
                    "content": f"📂 Loaded **{fname}** (`{dept_tag}`) from database ({count} chunks).",
                    "sources": [],
                    "time": ts(),
                }]
                st.rerun()
    else:
        st.markdown(f'<div class="status-idle">No documents authorized for {selected_role_label}.</div>', unsafe_allow_html=True)

    st.divider()

    # ── Status ─────────────────────────────────────────────────────────────────
    if st.session_state.doc_ready:
        st.markdown(f"""
        <div class="status-ready">
            🟢 <strong>Active Document</strong><br>
            📄 {st.session_state.doc_name}<br>
            🔢 {st.session_state.chunk_count} chunks indexed
        </div>
        """, unsafe_allow_html=True)
        if st.button("📋 Summarize Whole Document", key="btn_whole_doc_summary", use_container_width=True, type="secondary"):
            st.session_state["trigger_summary_query"] = f"Provide a complete whole document summary of {st.session_state.doc_name}"
            st.rerun()
    elif stored:
        st.markdown(f"""
        <div class="status-ready">
            🔎 <strong>Searching {len(stored)} authorized files</strong><br>
            🛡️ Role: {selected_role_label}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-idle">⏳ No authorized document selected</div>', unsafe_allow_html=True)

    st.divider()

    # ── Settings ───────────────────────────────────────────────────────────────
    st.markdown("**⚙️ Settings**")
    top_k = st.slider("Sources to retrieve", 3, 12, 7, help="More sources = richer, more detailed long-form explanation")
    show_sources = st.toggle("Show source chunks", value=True, help="Display document excerpts used to answer")
    currency_pref = st.selectbox(
        "💰 Cost Display Currency",
        options=["Both ($ & ₹)", "USD ($)", "INR (₹)"],
        index=0,
        help="Currency format for query cost badges",
    )

    st.divider()



    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear", use_container_width=True, help="Clear chat history"):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.button("🔄 Reset", use_container_width=True, help="Reset document selection"):
            st.session_state.doc_ready = False
            st.session_state.doc_name = ""
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()

    # ── Session Telemetry Summary ──────────────────────────────────────────────
    q_count, sess_usd, sess_inr, sess_tokens = compute_session_totals(st.session_state.messages)
    if q_count > 0:
        st.divider()
        st.markdown("**📊 Session Usage**")
        m1, m2 = st.columns(2)
        cost_str = (
            f"${sess_usd:.4f}" if "USD" in currency_pref
            else f"₹{sess_inr:.3f}" if "INR" in currency_pref
            else f"${sess_usd:.4f} / ₹{sess_inr:.2f}"
        )
        m1.metric("Queries", f"{q_count}")
        m2.metric("Tokens", f"{sess_tokens:,}")
        st.caption(f"💰 **Session Total:** `{cost_str}`")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════
# Header
col_h1, col_h2 = st.columns([3, 1.4])
with col_h1:
    st.markdown('<p class="app-header">🧠 NexusRAG</p>', unsafe_allow_html=True)
    st.markdown('<p class="app-subheader">Supervised Multi-Agent RAG Platform — Powered by LangGraph & FastAPI</p>', unsafe_allow_html=True)

with col_h2:
    if st.session_state.doc_ready:
        safe_doc = html.escape(st.session_state.doc_name)
        st.markdown(f"""
        <div style="text-align:right; padding-top:0.6rem;">
            <span style="background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.3);
                         border-radius:20px; padding:5px 12px; color:#6ee7b7; font-size:0.78rem;">
                🟢 {safe_doc}
            </span>
        </div>
        """, unsafe_allow_html=True)
    else:
        safe_role = html.escape(selected_role_label)
        st.markdown(f"""
        <div style="text-align:right; padding-top:0.6rem;">
            <span style="background:rgba(99,102,241,0.12); border:1px solid rgba(99,102,241,0.35);
                         border-radius:20px; padding:5px 12px; color:#c4b5fd; font-size:0.78rem;">
                🛡️ {safe_role}
            </span>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ── Welcome screen & Quick Prompt Chips ────────────────────────────────────────
if not st.session_state.doc_ready and not st.session_state.messages:
    st.markdown("""
    <div class="welcome-card">
        <div style="font-size:3rem; margin-bottom:1rem;">🤖</div>
        <h2>Welcome to NexusRAG</h2>
        <p>Upload a <strong style="color:#c4b5fd">PDF or DOCX</strong> from the sidebar,
           select a previously indexed document, or ask a question across all authorized files.<br><br>
           Every answer is grounded in retrieved excerpts, audited for zero-hallucination citations,
           and tracked for real-time token & compute cost.</p>
        <br>
        <div style="display:flex; justify-content:center; gap:1.5rem; flex-wrap:wrap;">
            <div style="color:#6366f1; font-size:0.85rem;">📤 Upload & RBAC</div>
            <div style="color:#8b5cf6; font-size:0.85rem;">⚡ Hybrid + Rerank</div>
            <div style="color:#a78bfa; font-size:0.85rem;">🧮 Exact Table Math</div>
            <div style="color:#c4b5fd; font-size:0.85rem;">💰 Cost Telemetry</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if stored:
        st.markdown("<div style='text-align:center; color:#94a3b8; font-size:0.85rem; margin-bottom:0.6rem;'>Try a quick query across your authorized documents:</div>", unsafe_allow_html=True)
        qcol1, qcol2, qcol3 = st.columns(3)
        if qcol1.button("📋 Key rules & scope", use_container_width=True):
            st.session_state["trigger_summary_query"] = "What are the main scope, applicability, and key rules in the documents?"
            st.rerun()
        if qcol2.button("🚫 Exclusions & exceptions", use_container_width=True):
            st.session_state["trigger_summary_query"] = "Which areas, cases, or items are specifically excluded or exempt?"
            st.rerun()
        if qcol3.button("📊 Key numerical thresholds", use_container_width=True):
            st.session_state["trigger_summary_query"] = "List the main numerical limits, caps, or dimensional requirements."
            st.rerun()

# ── Render chat history ────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧠" if msg["role"] == "assistant" else "👤"):
        st.markdown(msg["content"])

        # Timestamp & Cost Badge
        if msg.get("time"):
            cost_tag = format_cost_tag(msg.get("cost_info", {}), currency_pref) if msg["role"] == "assistant" else ""
            st.markdown(f'<div class="msg-timestamp"><span>{msg["time"]}</span>{cost_tag}</div>', unsafe_allow_html=True)

        if msg["role"] == "assistant":
            if show_sources and msg.get("sources"):
                render_sources(msg["sources"])
            render_trace(msg.get("trace", {}), msg.get("cost_info", {}), user_role)

# ── Chat input ─────────────────────────────────────────────────────────────────
prompt = st.chat_input(
    placeholder=(
        "Ask anything about your document…"
        if st.session_state.doc_ready
        else "Ask across all stored documents…" if stored
        else "Upload a document first…"
    ),
    disabled=not st.session_state.doc_ready and not stored,
)

if not prompt and st.session_state.get("trigger_summary_query"):
    prompt = st.session_state.pop("trigger_summary_query")

if prompt:
    # Show user message
    now = ts()
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": [], "time": now})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)
        st.markdown(f'<div class="msg-timestamp">{now}</div>', unsafe_allow_html=True)

    # Stream AI response
    with st.chat_message("assistant", avatar="🧠"):
        try:
            client = get_backend_client()
            stream_meta = {}

            def _token_stream():
                for evt in client.stream_chat(
                    query=prompt,
                    chat_history=st.session_state.chat_history,
                    top_k=top_k,
                    document_scope=st.session_state.doc_name if st.session_state.doc_ready else None,
                    user_role=user_role,
                    session_id=st.session_state.session_id,
                ):
                    if evt["event"] == "token":
                        tok = evt["data"].get("token", "")
                        if tok:
                            yield tok
                    elif evt["event"] == "metadata":
                        stream_meta.update(evt["data"])
                    elif evt["event"] == "error":
                        raise RuntimeError(evt["data"].get("message", "Stream error"))

            answer_placeholder = st.empty()
            response_text = answer_placeholder.write_stream(_token_stream())

            citation_error = stream_meta.get("citation_error")
            if citation_error:
                response_text = (
                    "I couldn't provide a verified answer because the response "
                    "did not cite valid retrieved sources. Please try rephrasing "
                    "the question."
                )
                answer_placeholder.empty()
                answer_placeholder.warning(f"⚠️ Answer withheld: {citation_error}")

            sources = stream_meta.get("sources", [])
            trace = stream_meta.get("trace", {})
            cost_info = stream_meta.get("cost_info", {})
            if stream_meta.get("guardrail_blocked"):
                sources = []
            now_ai = ts()

            cost_tag = format_cost_tag(cost_info, currency_pref)
            st.markdown(f'<div class="msg-timestamp"><span>{now_ai}</span>{cost_tag}</div>', unsafe_allow_html=True)

            if show_sources and sources:
                render_sources(sources)
            render_trace(trace, cost_info, user_role)

        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg:
                response_text = "⏳ Too many requests right now. Please wait a few seconds and try again."
            elif "401" in err_msg or "403" in err_msg:
                response_text = "🔒 Authorization failed for this document or endpoint."
            else:
                response_text = f"❌ Request failed: {err_msg}"
            sources = []
            trace = {}
            cost_info = {}
            now_ai = ts()
            st.error(response_text)

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "sources": sources,
        "trace": trace,
        "cost_info": cost_info,
        "time": now_ai,
    })
    st.session_state.chat_history = (
        st.session_state.chat_history + [(prompt, response_text)]
    )[-10:]
