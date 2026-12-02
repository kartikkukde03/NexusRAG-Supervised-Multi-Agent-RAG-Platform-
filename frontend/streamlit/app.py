import datetime
import html
import time
import uuid

import streamlit as st
from dotenv import load_dotenv

import os

load_dotenv()

def _rbac_ui_enabled() -> bool:
    val = os.getenv("SHOW_RBAC_CONTROLS", "true").strip().lower()
    return val not in {"0", "false", "no"}

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NexusRAG — Document Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Warm Tactile Light Workspace CSS ───────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #18181B;
}

.stApp {
    background-color: #FAF9F7;
}

[data-testid="stMainBlockContainer"],
.main .block-container {
    padding-top: 4.25rem !important;
    padding-bottom: 3rem !important;
    max-width: 960px !important;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(250, 249, 247, 0.92);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid rgba(229, 228, 223, 0.65);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #F3F2EE !important;
    border-right: 1px solid #E5E4DF !important;
}

[data-testid="stSidebar"] .block-container,
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: 1.25rem !important;
}

.brand-card {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 0 0.85rem 0;
    border-bottom: 1px solid #E5E4DF;
    margin-bottom: 0.9rem;
}

.brand-mark {
    width: 32px;
    height: 32px;
    border-radius: 8px;
    background: #18181B;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.95rem;
    flex-shrink: 0;
}

.brand-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #18181B;
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.brand-sub {
    font-size: 0.74rem;
    color: #71717A;
    margin-top: 1px;
}

.sidebar-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #71717A;
    margin: 0.95rem 0 0.45rem 0;
}

.sidebar-empty {
    font-size: 0.8rem;
    color: #52525B;
    background: #FFFFFF;
    border: 1px solid #E5E4DF;
    border-radius: 10px;
    padding: 0.75rem 0.85rem;
    line-height: 1.45;
}

/* ── Top Header Bar ── */
.scope-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #18181B;
    letter-spacing: -0.015em;
}

.scope-sub {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 0.78rem;
    color: #52525B;
    margin-top: 3px;
}

.live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #16A34A;
    display: inline-block;
}

.live-dot-idle {
    background: #A1A1AA;
}

/* ── Elevated Metric Strip ── */
.stat-card {
    background: #FFFFFF;
    border: 1px solid #E5E4DF;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: 0 1px 2px rgba(24, 24, 27, 0.04);
}

.stat-kicker {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #71717A;
}

.stat-value {
    font-size: 1.2rem;
    font-weight: 700;
    color: #18181B;
    margin-top: 2px;
    letter-spacing: -0.02em;
}

.stat-note {
    font-size: 0.74rem;
    color: #52525B;
    margin-top: 2px;
}

/* ── Hero ── */
.hero-wrap {
    padding: 1.2rem 0 0.9rem 0;
}

.hero-wrap h1 {
    font-size: 1.8rem;
    font-weight: 700;
    color: #18181B;
    letter-spacing: -0.03em;
    margin: 0 0 0.45rem 0;
    line-height: 1.2;
}

.hero-wrap p {
    font-size: 0.94rem;
    color: #52525B;
    line-height: 1.55;
    max-width: 660px;
    margin: 0;
}

/* ── Buttons & Interactive Cards ── */
.stButton > button,
.stDownloadButton > button {
    border-radius: 9px !important;
    font-weight: 500 !important;
    font-size: 0.83rem !important;
    border: 1px solid #E5E4DF !important;
    background-color: #FFFFFF !important;
    color: #18181B !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 2.45rem !important;
    line-height: 1.35 !important;
    box-shadow: 0 1px 2px rgba(24, 24, 27, 0.04) !important;
    transition: transform 0.12s ease, border-color 0.15s ease, box-shadow 0.15s ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #CBD5E1 !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(24, 24, 27, 0.06) !important;
    transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
    background-color: #18181B !important;
    border-color: #18181B !important;
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover {
    background-color: #27272A !important;
    border-color: #27272A !important;
}

/* Sidebar document list */
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.5rem 0.75rem !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #FFFFFF !important;
    border-color: #2563EB !important;
    border-left: 3px solid #2563EB !important;
    color: #1D4ED8 !important;
    font-weight: 600 !important;
}

/* Starter action cards in main canvas */
.prompt-section-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #71717A;
    margin: 1.15rem 0 0.5rem 0;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border: 1px dashed #D4D4D8 !important;
    border-radius: 10px !important;
    padding: 0.3rem !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    padding: 0.95rem 1.15rem !important;
    border-radius: 12px !important;
    margin-bottom: 0.75rem !important;
    background-color: #FFFFFF !important;
    border: 1px solid #E5E4DF !important;
    box-shadow: 0 1px 3px rgba(24, 24, 27, 0.04);
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: #F3F2EE !important;
    border: 1px solid #E5E4DF !important;
    box-shadow: none !important;
}

[data-testid="stChatMessageAvatarUser"] {
    background-color: #18181B !important;
    color: #FFFFFF !important;
}

[data-testid="stChatMessageAvatarAssistant"] {
    background-color: #EFF6FF !important;
    color: #1D4ED8 !important;
    border: 1px solid #BFDBFE !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #18181B;
    line-height: 1.65;
    font-size: 0.94rem;
}

/* ── Tabs inside Assistant Cards ── */
[data-testid="stTabs"] button[role="tab"] {
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: #52525B !important;
    padding: 0.35rem 0.75rem !important;
}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #2563EB !important;
    font-weight: 600 !important;
}

/* ── Metadata Footer ── */
.msg-meta {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #71717A;
    margin-top: 0.55rem;
}

.meta-chip {
    background: #FAF9F7;
    border: 1px solid #E5E4DF;
    border-radius: 5px;
    padding: 2px 7px;
    color: #52525B;
}

/* ── Source cards ── */
.source-card {
    background: #FAF9F7;
    border: 1px solid #E5E4DF;
    border-left: 3px solid #2563EB;
    border-radius: 8px;
    padding: 0.75rem 0.95rem;
    margin: 0.45rem 0;
    font-size: 0.84rem;
    color: #27272A;
    line-height: 1.55;
}

.source-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    color: #1D4ED8;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 4px;
}

/* ── Pipeline flow chips ── */
.flow-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin: 0.35rem 0 0.65rem 0;
}

.flow-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    background: #F3F2EE;
    border: 1px solid #E5E4DF;
    color: #18181B;
    border-radius: 6px;
    padding: 3px 8px;
}

.flow-arrow {
    color: #A1A1AA;
    font-size: 0.75rem;
}

/* ── Chat Input ── */
[data-testid="stChatInput"] {
    border: 1px solid #D4D4D8 !important;
    border-radius: 12px !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 2px 8px rgba(24, 24, 27, 0.04);
}

[data-testid="stChatInput"]:focus-within {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
}

hr {
    border-color: #E5E4DF !important;
    margin: 0.85rem 0 !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Session state ──────────────────────────────────────────────────────────────
defaults = {
    "chat_history": [],
    "messages": [],
    "doc_ready": False,
    "doc_name": "",
    "chunk_count": 0,
    "session_id": f"st_{uuid.uuid4().hex}",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


@st.cache_resource(show_spinner="Connecting to workspace backend...")
def get_backend_client():
    from client import resolve_backend_client

    return resolve_backend_client()


def ts() -> str:
    return datetime.datetime.now().strftime("%H:%M")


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


def format_cost_tag(cost_info: dict, currency_mode: str = "USD ($)") -> str:
    """Format subtle monospace cost, token, and latency tags."""
    if not cost_info or not isinstance(cost_info, dict):
        return ""

    usd_val = cost_info.get("formatted_usd", "$0.00000")
    inr_val = cost_info.get("formatted_inr", "₹0.00")
    tokens = cost_info.get("total_tokens", 0)
    latency = cost_info.get("latency_seconds", 0.0)

    if "INR" in currency_mode and "USD" not in currency_mode:
        cost_label = inr_val
    elif "Both" in currency_mode:
        cost_label = f"{usd_val} / {inr_val}"
    else:
        cost_label = usd_val

    parts = []
    if tokens > 0:
        parts.append(f"{tokens:,} tokens")
    if latency > 0:
        parts.append(f"{latency:.1f}s")
    parts.append(cost_label)
    return "".join(f'<span class="meta-chip">{html.escape(p)}</span>' for p in parts)


def build_markdown_export(messages: list, scope_name: str) -> str:
    """Build a downloadable Markdown transcript with grounded source references."""
    lines = [f"# NexusRAG Session Notes — {scope_name}\n"]
    for msg in messages:
        role_label = "User" if msg["role"] == "user" else "NexusRAG"
        lines.append(f"## {role_label} ({msg.get('time', '')})\n")
        lines.append(msg.get("content", "") + "\n")
        sources = msg.get("sources") or []
        if sources:
            lines.append("**Sources:**")
            for idx, src in enumerate(sources, 1):
                fname = src.get("filename", "Document")
                pg = src.get("page_number")
                pg_str = f"p.{pg}" if pg is not None else "n/a"
                lines.append(f"- [S{idx}] {fname} ({pg_str})")
            lines.append("")
    return "\n".join(lines)


def render_source_cards(sources: list) -> None:
    """Render grounded source excerpts cleanly."""
    for i, src in enumerate(sources, 1):
        content = src.get("content", "")
        raw_preview = content[:420] + "..." if len(content) > 420 else content
        # Collapse blank lines so CommonMark never prematurely closes the HTML div
        preview = "<br>".join(
            html.escape(line.strip()) for line in raw_preview.splitlines() if line.strip()
        )
        filename = html.escape(str(src.get("filename", st.session_state.doc_name or "Document")))
        page_number = src.get("page_number")
        page_label = f"p.{page_number}" if page_number is not None else "unindexed page"
        content_type = str(src.get("content_type", "text")).upper()
        rerank_score = src.get("rerank_score")
        score_label = f" · score {rerank_score:.2f}" if rerank_score is not None else ""
        st.markdown(
            f'<div class="source-card">'
            f'<div class="source-header">S{i} · {content_type} · {filename} · {page_label}{score_label}</div>'
            f'{preview}'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_trace_panel(trace: dict, cost_info: dict) -> None:
    """Render visual execution steps and cost metrics inside the Pipeline tab."""
    if not trace or not trace.get("steps"):
        st.caption("No pipeline telemetry captured for this message.")
        return
    step_labels = {
        "guardrails": "Guardrails",
        "planner": "Planner",
        "retrieval": "Hybrid Retrieval",
        "evidence_analyst": "Evidence Analyst",
        "table_analyst": "Table Math",
        "answer_writer": "Answer Writer",
        "citation_validator": "Citation Check",
        "citation_repair": "Citation Repair",
        "no_evidence": "No Evidence",
    }
    pills = []
    for idx, step in enumerate(trace["steps"]):
        if idx > 0:
            pills.append('<span class="flow-arrow">→</span>')
        pills.append(f'<span class="flow-pill">{html.escape(step_labels.get(step, step))}</span>')
    st.markdown(f'<div class="flow-row">{"".join(pills)}</div>', unsafe_allow_html=True)

    details = trace.get("details", {})
    cost_meta = trace.get("cost") or cost_info
    if cost_meta:
        c1, c2, c3 = st.columns(3)
        c1.metric("Tokens", f"{cost_meta.get('total_tokens', 0):,}")
        c2.metric("Latency", f"{cost_meta.get('latency_seconds', 0):.2f}s")
        c3.metric("Cost (USD)", cost_meta.get("formatted_usd", "$0.00000"))

    if details.get("guardrails"):
        g = details["guardrails"]
        st.caption(
            f"**Guardrails:** `{g.get('status')}` · "
            f"**PII Masked:** `{g.get('pii_masked', False)}`"
        )
    if details.get("planner"):
        p = details["planner"]
        st.caption(f"**Intent:** `{p.get('intent')}` · **Retrieval query:** `{p.get('retrieval_query')}`")
    if details.get("retrieval"):
        r = details["retrieval"]
        st.caption(
            f"**Strategy:** `{r.get('method', 'Hybrid Search')}` · "
            f"**Chunks retrieved:** `{r.get('chunks_retrieved')}`"
        )
    if details.get("evidence_analyst"):
        ea = details["evidence_analyst"]
        st.caption(f"**Expanded query:** `{ea.get('expansion_query')}`")
    if details.get("table_analyst"):
        st.caption(f"**Deterministic calculation:** `{details['table_analyst'].get('output')}`")
    if details.get("citation_validator"):
        st.caption(f"**Citation verification:** `{details['citation_validator'].get('status')}`")


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Workspace Library & Quick Actions
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        """
        <div class="brand-card">
            <div class="brand-mark">N</div>
            <div>
                <div class="brand-title">NexusRAG</div>
                <div class="brand-sub">Document Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if _rbac_ui_enabled():
        st.markdown('<div class="sidebar-label">Access Role (RBAC)</div>', unsafe_allow_html=True)
        role_map = {
            "Admin (All Access)": "admin",
            "Public / Guest": "public",
            "Urban Planner": "planner",
            "HR Manager": "hr",
            "Medical Officer": "medical",
            "Legal Lead": "legal",
        }
        selected_role_label = st.selectbox(
            "Active role",
            list(role_map.keys()),
            index=0,
            label_visibility="collapsed",
            help="Enforces SQL/Chroma pre-retrieval clearance and department isolation.",
        )
        user_role = role_map[selected_role_label]
    else:
        selected_role_label = "Workspace"
        user_role = "admin"

    st.markdown('<div class="sidebar-label">Add Document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload PDF or DOCX",
        type=["pdf", "docx"],
        label_visibility="collapsed",
        help="Upload a PDF or DOCX to extract text, tables, and page citations.",
    )

    if uploaded_file is not None:
        if _rbac_ui_enabled():
            clearance_options = {
                "General Public (Public)": ("public", "general"),
                "Urban Planning (Internal)": ("internal", "urban_planning"),
                "Legal & Regulatory (Internal)": ("internal", "legal"),
                "HR / Employment (Confidential)": ("confidential", "hr"),
                "Healthcare / Medical (Confidential)": ("confidential", "medical"),
            }
            selected_clearance = st.selectbox(
                "Clearance & department",
                list(clearance_options.keys()),
                index=0,
                help="Assign security clearance and department tag for RBAC enforcement.",
            )
            target_class, target_dept = clearance_options[selected_clearance]
        else:
            target_class, target_dept = "public", "general"

        if st.button("Upload & Index Document", use_container_width=True, type="primary"):
            progress = st.progress(0, text="Preparing file...")
            try:
                client = get_backend_client()
                progress.progress(30, text="Uploading to workspace...")

                def _on_status(st_val: str) -> None:
                    if st_val == "queued":
                        progress.progress(45, text="Queued for indexing...")
                    elif st_val == "processing":
                        progress.progress(70, text="Streaming pages & indexing chunks...")

                upload_res = client.ingest_file(
                    file_bytes=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                    classification=target_class,
                    department=target_dept,
                    user_role=user_role,
                    status_callback=_on_status,
                )
                chunk_count = upload_res.get("chunk_count", 0)
                progress.progress(100, text="Indexed")
                time.sleep(0.2)
                progress.empty()

                st.session_state.doc_ready = True
                st.session_state.doc_name = uploaded_file.name
                st.session_state.chunk_count = chunk_count
                st.session_state.chat_history = []
                st.session_state.messages = [
                    {
                        "role": "assistant",
                        "content": (
                            f"**{uploaded_file.name}** is indexed ({chunk_count} chunks · `{target_class}`) and ready for questions."
                        ),
                        "sources": [],
                        "time": ts(),
                    }
                ]
                st.rerun()
            except Exception as e:
                progress.empty()
                st.error(f"Upload failed: {e}")

    st.markdown('<div class="sidebar-label">Library</div>', unsafe_allow_html=True)
    try:
        client = get_backend_client()
        doc_records = client.list_documents(user_role=user_role)
        backend_online = True
        backend_label = getattr(client, "mode_label", "Connected")
    except Exception:
        doc_records = []
        backend_online = False
        backend_label = "Offline"

    stored = [rec["filename"] for rec in doc_records]
    total_indexed_chunks = sum(int(rec.get("chunk_count", 0)) for rec in doc_records)

    if doc_records:
        if st.button(
            f"All documents · {len(doc_records)} files",
            key="search_all_documents",
            use_container_width=True,
            type="primary" if not st.session_state.doc_ready else "secondary",
        ):
            st.session_state.doc_ready = False
            st.session_state.doc_name = ""
            st.session_state.chunk_count = 0
            st.session_state.chat_history = []
            st.session_state.messages = []
            st.rerun()

        for rec in doc_records:
            fname = rec["filename"]
            count = rec.get("chunk_count", 0)
            is_active = st.session_state.doc_ready and fname == st.session_state.doc_name
            display_label = fname if len(fname) <= 26 else f"{fname[:23]}..."
            if st.button(
                f"{display_label} · {count}",
                key=f"doc_{fname}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
                help=f"{fname} ({count} chunks)",
            ):
                st.session_state.doc_ready = True
                st.session_state.doc_name = fname
                st.session_state.chunk_count = count
                st.session_state.chat_history = []
                st.session_state.messages = []
                st.rerun()

        if st.session_state.doc_ready:
            st.markdown('<div class="sidebar-label">Document Actions</div>', unsafe_allow_html=True)
            if st.button("Summarize full document", key="btn_whole_doc_summary", use_container_width=True):
                st.session_state["trigger_query"] = (
                    f"Provide a complete whole document summary of {st.session_state.doc_name}"
                )
                st.rerun()
            if st.button("Extract key tables & figures", key="btn_extract_tables", use_container_width=True):
                st.session_state["trigger_query"] = (
                    f"List the main numerical metrics, tables, and limits in {st.session_state.doc_name}."
                )
                st.rerun()
            if st.button("Find exclusions & risks", key="btn_extract_risks", use_container_width=True):
                st.session_state["trigger_query"] = (
                    f"What exclusions, exceptions, constraints, or risks are specified in {st.session_state.doc_name}?"
                )
                st.rerun()
    else:
        st.markdown(
            '<div class="sidebar-empty">Your workspace library is empty. Upload a PDF or DOCX above to begin indexing.</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    with st.expander("Settings & Telemetry", expanded=False):
        top_k = st.slider(
            "Excerpts per query",
            3,
            12,
            7,
            help="Controls how many chunks are retrieved for synthesis.",
        )
        currency_pref = st.selectbox(
            "Cost display",
            options=["USD ($)", "INR (₹)", "Both ($ & ₹)"],
            index=0,
        )
        q_count, sess_usd, sess_inr, sess_tokens = compute_session_totals(st.session_state.messages)
        if q_count > 0:
            st.caption(
                f"Session: {q_count} queries · {sess_tokens:,} tok · "
                f"${sess_usd:.4f} (₹{sess_inr:.2f})"
            )
        st.caption(f"Engine: {backend_label.replace('🔌 ', '').replace('⚡ ', '')}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CANVAS
# ══════════════════════════════════════════════════════════════════════════════
top_left, top_right = st.columns([2.9, 1.9])

with top_left:
    dot_class = "live-dot" if backend_online else "live-dot live-dot-idle"
    role_tag = f" · Role: {html.escape(user_role)}" if _rbac_ui_enabled() else ""
    if st.session_state.doc_ready:
        safe_doc = html.escape(st.session_state.doc_name)
        st.markdown(
            f"""
            <div class="scope-title">{safe_doc}</div>
            <div class="scope-sub">
                <span class="{dot_class}"></span>
                <span>{st.session_state.chunk_count} chunks · Focused scope{role_tag}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif stored:
        st.markdown(
            f"""
            <div class="scope-title">All Workspace Documents</div>
            <div class="scope-sub">
                <span class="{dot_class}"></span>
                <span>{len(stored)} document(s) · {total_indexed_chunks} chunks{role_tag}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="scope-title">Document Workspace</div>
            <div class="scope-sub">
                <span class="{dot_class}"></span>
                <span>{'Ready — upload a file to start' if backend_online else 'Backend waking up or offline'}{role_tag}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

with top_right:
    a1, a2, a3 = st.columns(3)
    with a1:
        export_scope = st.session_state.doc_name if st.session_state.doc_ready else "All_Documents"
        export_text = build_markdown_export(st.session_state.messages, export_scope)
        st.download_button(
            "Export",
            data=export_text,
            file_name=f"nexusrag_{export_scope.replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True,
            disabled=not st.session_state.messages,
            help="Download conversation and citations as Markdown",
        )
    with a2:
        if st.button("Clear", use_container_width=True, disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()
    with a3:
        if st.button("All docs", use_container_width=True, disabled=not st.session_state.doc_ready):
            st.session_state.doc_ready = False
            st.session_state.doc_name = ""
            st.session_state.chunk_count = 0
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()

st.divider()

# ── Empty State ────────────────────────────────────────────────────────────────
if not st.session_state.messages:
    heading = (
        f"Explore {st.session_state.doc_name}"
        if st.session_state.doc_ready
        else "Ask anything across your workspace"
    )
    st.markdown(
        f"""
        <div class="hero-wrap">
            <h1>{html.escape(heading)}</h1>
            <p>
                Every response is verified against retrieved source chunks with page-level citations,
                deterministic table arithmetic, and inspectable pipeline telemetry.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-kicker">Indexed Library</div>
                <div class="stat-value">{len(stored)} file(s)</div>
                <div class="stat-note">{total_indexed_chunks} searchable chunks</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="stat-card">
                <div class="stat-kicker">Retrieval Engine</div>
                <div class="stat-value">Hybrid + RRF</div>
                <div class="stat-note">Semantic + full-text fusion</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="stat-card">
                <div class="stat-kicker">Verification</div>
                <div class="stat-value">Strict [S1]</div>
                <div class="stat-note">Citations + Decimal table math</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if stored:
        st.markdown('<div class="prompt-section-label">Quick Actions</div>', unsafe_allow_html=True)
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            if st.button(
                "Executive Overview — Summarize scope & core purpose",
                key="starter_overview",
                use_container_width=True,
            ):
                st.session_state["trigger_query"] = (
                    f"What is {st.session_state.doc_name} about?"
                    if st.session_state.doc_ready
                    else "What are these documents about?"
                )
                st.rerun()
        with r1c2:
            if st.button(
                "Rules & Requirements — Extract key obligations",
                key="starter_rules",
                use_container_width=True,
            ):
                st.session_state["trigger_query"] = (
                    "What are the main scope, rules, and key requirements?"
                )
                st.rerun()

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            if st.button(
                "Tables & Thresholds — Inspect numbers and totals",
                key="starter_numbers",
                use_container_width=True,
            ):
                st.session_state["trigger_query"] = (
                    "List the main numerical figures, limits, or table totals mentioned."
                )
                st.rerun()
        with r2c2:
            if st.button(
                "Exceptions & Gaps — Surface exclusions and risks",
                key="starter_risks",
                use_container_width=True,
            ):
                st.session_state["trigger_query"] = (
                    "Which cases, items, or areas are excluded, restricted, or flagged as risks?"
                )
                st.rerun()

# ── Chat History (Interactive Tabbed Cards) ────────────────────────────────────
last_assistant_idx = max(
    (idx for idx, m in enumerate(st.session_state.messages) if m["role"] == "assistant"),
    default=-1,
)

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
            if msg.get("time"):
                st.markdown(
                    f'<div class="msg-meta"><span>{html.escape(msg["time"])}</span></div>',
                    unsafe_allow_html=True,
                )
            continue

        sources = msg.get("sources") or []
        trace = msg.get("trace") or {}
        cost_info = msg.get("cost_info") or {}

        if sources or (trace and trace.get("steps")):
            tab_labels = ["Answer"]
            if sources:
                tab_labels.append(f"Sources ({len(sources)})")
            if trace and trace.get("steps"):
                tab_labels.append("Pipeline & Cost")

            tabs = st.tabs(tab_labels)
            with tabs[0]:
                st.markdown(msg["content"])
                meta_parts = []
                if msg.get("time"):
                    meta_parts.append(f"<span>{html.escape(msg['time'])}</span>")
                cost_html = format_cost_tag(cost_info, currency_pref)
                if cost_html:
                    meta_parts.append(cost_html)
                if meta_parts:
                    st.markdown(f'<div class="msg-meta">{"".join(meta_parts)}</div>', unsafe_allow_html=True)

            tab_pos = 1
            if sources:
                with tabs[tab_pos]:
                    render_source_cards(sources)
                tab_pos += 1
            if trace and trace.get("steps"):
                with tabs[tab_pos]:
                    render_trace_panel(trace, cost_info)
        else:
            st.markdown(msg["content"])
            if msg.get("time"):
                st.markdown(
                    f'<div class="msg-meta"><span>{html.escape(msg["time"])}</span></div>',
                    unsafe_allow_html=True,
                )

        # Follow-up chips on the latest substantive assistant answer
        if idx == last_assistant_idx and (sources or (trace and trace.get("steps"))):
            f1, f2, f3 = st.columns(3)
            with f1:
                if st.button("Give exact quotes", key=f"fu_quotes_{idx}", use_container_width=True):
                    st.session_state["trigger_query"] = (
                        "Quote the exact verbatim clauses and page numbers supporting your previous answer."
                    )
                    st.rerun()
            with f2:
                if st.button("Summarize in bullets", key=f"fu_bullets_{idx}", use_container_width=True):
                    st.session_state["trigger_query"] = (
                        "Condense your previous answer into concise executive bullet points with citations."
                    )
                    st.rerun()
            with f3:
                if st.button("Check exceptions", key=f"fu_exc_{idx}", use_container_width=True):
                    st.session_state["trigger_query"] = (
                        "Are there any exceptions, caveats, or conditions attached to what you just explained?"
                    )
                    st.rerun()

# ── Chat Input & Streaming ─────────────────────────────────────────────────────
prompt = st.chat_input(
    placeholder=(
        f"Ask a question about {st.session_state.doc_name}..."
        if st.session_state.doc_ready
        else "Ask across your indexed documents..."
        if stored
        else "Upload a PDF or DOCX first..."
    ),
    disabled=not st.session_state.doc_ready and not stored,
)

if not prompt and st.session_state.get("trigger_query"):
    prompt = st.session_state.pop("trigger_query")

if prompt:
    now = ts()
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": [], "time": now})
    with st.chat_message("user"):
        st.markdown(prompt)
        st.markdown(f'<div class="msg-meta"><span>{now}</span></div>', unsafe_allow_html=True)

    with st.chat_message("assistant"):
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

            sources = stream_meta.get("sources", [])
            trace = stream_meta.get("trace", {})
            cost_info = stream_meta.get("cost_info", {})
            if stream_meta.get("guardrail_blocked"):
                sources = []
            now_ai = ts()

        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg:
                response_text = "Rate limit reached right now. Please wait a few seconds and retry."
            elif "401" in err_msg or "403" in err_msg:
                response_text = "Authorization failed for this workspace endpoint."
            else:
                response_text = f"Request failed: {err_msg}"
            sources = []
            trace = {}
            cost_info = {}
            now_ai = ts()

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response_text,
            "sources": sources,
            "trace": trace,
            "cost_info": cost_info,
            "time": now_ai,
        }
    )
    st.session_state.chat_history = (
        st.session_state.chat_history + [(prompt, response_text)]
    )[-10:]
    st.rerun()
