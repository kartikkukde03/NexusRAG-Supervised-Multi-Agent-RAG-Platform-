"""
src/chat_service.py

Application Service / Presentation Facade for the Streamlit UI and client applications.

Coordinates:
  - LLM client initialization and fallback failover (Gemini -> Groq)
  - Document ingestion through the retrieval layer
  - Supervised execution of the MultiAgentRAGGraph
  - Session-level caching of citations and execution traces
"""

from __future__ import annotations

import contextvars
import logging
import os
import re
import shutil
import tempfile
import uuid
from typing import Any, Dict, Generator, List, Optional, Tuple

from dotenv import load_dotenv

# Suppress noisy Google GenAI AFC log spam
logging.getLogger("google_genai").setLevel(logging.ERROR)
logging.getLogger("google.genai").setLevel(logging.ERROR)

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from src.config import Settings, get_settings
from src.agents.contracts import AgentQueryResult
from src.retrieval.data_loader import load_all_documents
from src.orchestration.graph import MultiAgentRAGGraph
from src.services.citation_service import CitationService
from src.services.table_service import TableService
from src.services.cost_service import CostService, CostTracker
from src.guardrails.nemo_guardrail import NeMoGuardrailService as AccessControlGuardrail

load_dotenv()

# Request-scoped tracker so concurrent users never overwrite each other's token counts
_active_cost_tracker: contextvars.ContextVar[Optional[CostTracker]] = contextvars.ContextVar(
    "active_cost_tracker", default=None
)

_default_settings = get_settings()
DEFAULT_LLM_MODEL = _default_settings.llm_primary_model
EMBEDDING_MODEL = _default_settings.embedding_model
CHUNK_SIZE = _default_settings.chunk_size
CHUNK_OVERLAP = _default_settings.chunk_overlap
TOP_K = _default_settings.top_k
MAX_HISTORY_TURNS = _default_settings.max_history_turns
NO_EVIDENCE_MESSAGE = "The provided excerpt does not contain information regarding"
CITATION_FAILURE_MESSAGE = (
    "I couldn't provide a verified answer because the response did not cite "
    "valid retrieved sources. Please try rephrasing the question."
)


class ChatService:
    """
    Application service coordinating document ingestion, agent orchestration,
    and presentation-layer queries.

    Usage:
        service = ChatService()
        service.ingest(file_path, filename)
        for token in service.stream("question", chat_history):
            print(token, end="")
        sources = service.get_last_sources()
    """

    def __init__(
        self,
        llm_model: Optional[str] = None,
        enable_multiagent: Optional[bool] = None,
        settings: Optional[Settings] = None,
    ):
        cfg = settings or get_settings()
        self.settings = cfg
        chosen_model = llm_model or cfg.llm_primary_model
        gemini_api_key = cfg.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        groq_api_key = cfg.groq_api_key or os.getenv("GROQ_API_KEY", "")

        self.fallback_llm = None

        # Prefer Google Gemini (1M+ token context), with Groq fallback
        if gemini_api_key and ("gemini" in chosen_model.lower() or not groq_api_key):
            actual_model = chosen_model if "gemini" in chosen_model.lower() else cfg.llm_primary_model
            self.llm = ChatGoogleGenerativeAI(
                model=actual_model,
                google_api_key=gemini_api_key,
                temperature=cfg.llm_temperature,
                max_retries=cfg.llm_max_retries,
            )
            model_info = f"Google Gemini ({actual_model})"
            if groq_api_key:
                self.fallback_llm = ChatGroq(
                    groq_api_key=groq_api_key, model_name=cfg.llm_fallback_model
                )
        else:
            actual_model = (
                chosen_model if "gemini" not in chosen_model.lower() else cfg.llm_fallback_model
            )
            self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=actual_model)
            model_info = f"Groq ({actual_model})"
            if gemini_api_key:
                self.fallback_llm = ChatGoogleGenerativeAI(
                    model=cfg.llm_primary_model,
                    google_api_key=gemini_api_key,
                    temperature=cfg.llm_temperature,
                )

        if cfg.is_postgres_backend():
            from src.retrieval.postgres_vectorstore import PostgresVectorStore

            self.vectorstore = PostgresVectorStore(
                database_url=cfg.resolved_database_url(),
                embedding_model=cfg.embedding_model,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                reranker_model=cfg.reranker_model,
                embedding_dim=cfg.embedding_dim,
                embedding_provider=cfg.embedding_provider,
                gemini_api_key=gemini_api_key,
                gemini_embedding_model=cfg.gemini_embedding_model,
                enable_reranker=cfg.enable_reranker,
            )
        else:
            from src.retrieval.chroma_vectorstore import ChromaVectorStore

            self.vectorstore = ChromaVectorStore(
                persist_dir=cfg.vector_store_dir,
                embedding_model=cfg.embedding_model,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )

        self.ingested_filename: Optional[str] = None
        self.chunk_count: int = 0
        self._last_sources: List[dict] = []
        self._last_citation_error: Optional[str] = None
        self._last_trace: dict = {}
        self.enable_multiagent = (
            cfg.enable_multiagent if enable_multiagent is None else enable_multiagent
        )

        # Cost tracking & financial accounting
        self.llm_model_name: str = actual_model
        self.cost_service = CostService(
            server_hourly_rate_usd=cfg.server_hourly_rate_usd,
            usd_to_inr_rate=cfg.usd_to_inr_rate,
        )
        self._current_cost_tracker: Optional[CostTracker] = None
        self._last_cost_info: dict = {}

        # Instantiate shared services
        self.table_service = TableService()
        self.citation_service = CitationService()

        # Multi-Agent StateGraph
        self.multiagent_graph = MultiAgentRAGGraph(
            vectorstore=self.vectorstore,
            llm_invoker=self._invoke_llm,
            llm_streamer=self._stream_llm,
            table_service=self.table_service,
            citation_service=self.citation_service,
            enable_evidence_analyst=cfg.enable_evidence_analyst,
            enable_guardrails=cfg.enable_guardrails,
            enable_semantic_guardrail=cfg.enable_semantic_guardrail,
            enable_nemo_guardrails=cfg.enable_nemo_guardrails,
        )

        print(f"[RAGPipeline] Initialized with LLM: {model_info} (Multi-Agent: {self.enable_multiagent})")

    # ── LLM invocation ─────────────────────────────────────────────────────────

    @staticmethod
    def _extract_text_content(content: object) -> str:
        """Ensure LLM response content is a clean string across all providers."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(item.get("text", ""))
                elif hasattr(item, "text"):
                    parts.append(str(item.text))
                else:
                    parts.append(str(item))
            return "".join(parts)
        if hasattr(content, "text"):
            return str(content.text)
        return str(content or "")

    @staticmethod
    def _prepare_messages(messages: list) -> list:
        """
        Ensure messages have valid content and include at least one user turn for Gemini API.
        Prevents 'contents are required.' ClientError when only SystemMessage is sent.
        """
        from langchain_core.messages import HumanMessage, SystemMessage
        if not messages:
            return [HumanMessage(content="Please assist.")]

        has_human = any(
            isinstance(m, HumanMessage)
            or getattr(m, "type", "") == "human"
            or (isinstance(m, dict) and m.get("role") == "user")
            for m in messages
        )
        if not has_human:
            sanitized = []
            for m in messages:
                content = getattr(m, "content", "") if not isinstance(m, dict) else m.get("content", "")
                if isinstance(m, SystemMessage) or (isinstance(m, dict) and m.get("role") == "system"):
                    sanitized.append(HumanMessage(content=str(content or "Please analyze.")))
                else:
                    sanitized.append(m)
            return sanitized

        return messages

    def _track_tokens(self, resp: object, messages: list, output_text: str, model_name: str = ""):
        """Extract token usage from response or heuristic and record in request-scoped CostTracker."""
        tracker = _active_cost_tracker.get() or getattr(self, "_current_cost_tracker", None)
        if tracker is None:
            return

        prompt_tokens = 0
        completion_tokens = 0

        if resp is not None:
            usage = getattr(resp, "usage_metadata", None)
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("input_tokens") or 0)
                completion_tokens = int(usage.get("output_tokens") or 0)

            if prompt_tokens == 0 and completion_tokens == 0:
                meta = getattr(resp, "response_metadata", {})
                if isinstance(meta, dict):
                    token_usage = meta.get("token_usage") or meta.get("usage") or {}
                    if isinstance(token_usage, dict):
                        prompt_tokens = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
                        completion_tokens = int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)

        # Robust heuristic fallback: ~4 characters per token
        if prompt_tokens == 0 and messages:
            total_prompt_chars = sum(len(str(getattr(m, "content", ""))) for m in messages)
            prompt_tokens = max(1, total_prompt_chars // 4)
        if completion_tokens == 0 and output_text:
            completion_tokens = max(1, len(output_text) // 4)

        chosen_model = model_name or getattr(self, "llm_model_name", "gemini-flash-lite-latest")
        tracker.add_tokens(prompt_tokens, completion_tokens, chosen_model)

    def _invoke_llm(self, messages: list) -> str:
        """Invoke primary LLM with automatic fallback on error."""
        import time
        messages = self._prepare_messages(messages)
        fallback = getattr(self, "fallback_llm", None)
        cooldown = getattr(self, "_primary_cooldown_until", 0.0)

        # If primary (Gemini) is in active 429 cooldown, route immediately to Groq fallback
        if fallback is not None and time.time() < cooldown:
            resp = fallback.invoke(messages)
            text = self._extract_text_content(resp.content)
            self._track_tokens(resp, messages, text, model_name="fallback")
            return text

        try:
            resp = self.llm.invoke(messages)
            text = self._extract_text_content(resp.content)
            self._track_tokens(resp, messages, text, model_name=getattr(self, "llm_model_name", "gemini-flash-lite-latest"))
            return text
        except Exception as primary_err:
            err_str = str(primary_err)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                self._primary_cooldown_until = time.time() + 60.0
                print("[RAGPipeline] Gemini 15 RPM Free Tier quota reached. Routing queries to Groq fallback for 60s...")
            else:
                print(f"[RAGPipeline] Primary LLM failed ({primary_err}). Falling back...")

            if fallback is not None:
                resp = fallback.invoke(messages)
                text = self._extract_text_content(resp.content)
                self._track_tokens(resp, messages, text, model_name="fallback")
                return text
            raise primary_err

    def _stream_llm(self, messages: list) -> Generator[str, None, None]:
        """Stream tokens from primary LLM with automatic fallback on failure."""
        import time
        messages = self._prepare_messages(messages)
        fallback = getattr(self, "fallback_llm", None)
        cooldown = getattr(self, "_primary_cooldown_until", 0.0)
        collected_tokens: list = []

        if fallback is not None and time.time() < cooldown:
            if hasattr(fallback, "stream"):
                try:
                    for chunk in fallback.stream(messages):
                        text = self._extract_text_content(chunk.content)
                        if text:
                            collected_tokens.append(text)
                            yield text
                    self._track_tokens(None, messages, "".join(collected_tokens), model_name="fallback")
                    return
                except Exception:
                    pass
            resp = fallback.invoke(messages)
            text = self._extract_text_content(resp.content)
            if text:
                self._track_tokens(resp, messages, text, model_name="fallback")
                yield text
            return

        if hasattr(self.llm, "stream"):
            had_tokens = False
            try:
                for chunk in self.llm.stream(messages):
                    text = self._extract_text_content(chunk.content)
                    if text:
                        had_tokens = True
                        collected_tokens.append(text)
                        yield text
                self._track_tokens(
                    None,
                    messages,
                    "".join(collected_tokens),
                    model_name=getattr(self, "llm_model_name", "gemini-flash-lite-latest"),
                )
            except Exception as primary_err:
                err_str = str(primary_err)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    self._primary_cooldown_until = time.time() + 60.0
                    print("[RAGPipeline] Gemini 15 RPM Free Tier quota reached. Streaming via Groq fallback for 60s...")

                if fallback is not None and not had_tokens:
                    collected_tokens.clear()
                    if hasattr(fallback, "stream"):
                        try:
                            for chunk in fallback.stream(messages):
                                text = self._extract_text_content(chunk.content)
                                if text:
                                    collected_tokens.append(text)
                                    yield text
                            self._track_tokens(None, messages, "".join(collected_tokens), model_name="fallback")
                            return
                        except Exception:
                            pass
                    resp = fallback.invoke(messages)
                    text = self._extract_text_content(resp.content)
                    if text:
                        self._track_tokens(resp, messages, text, model_name="fallback")
                        yield text
                elif not had_tokens:
                    resp = self._invoke_llm(messages)
                    if resp:
                        yield resp
                else:
                    raise primary_err
        else:
            yield self._invoke_llm(messages)

    # ── Ingest ─────────────────────────────────────────────────────────────────

    def ingest(
        self,
        file_path: str,
        filename: str = "",
        classification: Optional[str] = None,
        department: Optional[str] = None,
    ) -> int:
        """Load, chunk, embed, and persist a document into ChromaDB with RBAC metadata."""
        filename = filename or os.path.basename(file_path)
        doc_class = AccessControlGuardrail.register_document(
            filename, classification=classification, department=department
        )
        print(f"[RAGPipeline] Ingesting: {filename} (Classification: {doc_class}, Dept: {department or 'inferred'})")

        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf" and hasattr(self.vectorstore, "ingest_pdf_batched"):
            count = self.vectorstore.ingest_pdf_batched(
                file_path,
                filename=filename,
                classification=doc_class,
            )
            self.ingested_filename = filename
            self.chunk_count = count
            return count

        tmp_dir = tempfile.mkdtemp(prefix="rag_upload_")
        dest_path = os.path.join(tmp_dir, f"uploaded{ext}")
        shutil.copy2(file_path, dest_path)

        try:
            documents = load_all_documents(tmp_dir)
            if not documents:
                raise ValueError("Could not extract any text from the uploaded file.")
            for document in documents:
                document.metadata["filename"] = filename
                document.metadata["source"] = filename
                document.metadata["classification"] = doc_class
                table_context = document.metadata.get("table_context")
                if table_context:
                    context_lines = table_context.splitlines()
                    if context_lines and context_lines[0].startswith("Document: "):
                        context_lines[0] = f"Document: {filename}"
                    document.metadata["table_context"] = "\n".join(context_lines)
            count = self.vectorstore.build_from_documents(documents, filename=filename)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        self.ingested_filename = filename
        self.chunk_count = count
        return count

    # ── Graph resolution ───────────────────────────────────────────────────────

    def _get_or_create_graph(self) -> MultiAgentRAGGraph:
        graph = getattr(self, "multiagent_graph", None)
        if graph is not None:
            return graph

        vectorstore = getattr(self, "vectorstore", None)
        table_service = getattr(self, "table_service", None) or TableService()
        citation_service = getattr(self, "citation_service", None) or CitationService()

        # Invoker fallback for test doubles
        invoker = getattr(self, "_invoke_llm", None)
        if invoker is None:
            llm = getattr(self, "llm", None)
            if callable(llm):
                invoker = llm
            elif hasattr(llm, "invoke"):
                invoker = lambda msgs: self._extract_text_content(llm.invoke(msgs).content)
            else:
                invoker = lambda msgs: ""

        graph = MultiAgentRAGGraph(
            vectorstore=vectorstore,
            llm_invoker=invoker,
            llm_streamer=getattr(self, "_stream_llm", None),
            table_service=table_service,
            citation_service=citation_service,
        )
        self.multiagent_graph = graph
        return graph

    # ── Ask (Stateless + Backward-Compatible Wrapper) ─────────────────────────

    def ask_result(
        self,
        query: str,
        chat_history: Optional[List[Tuple[str, str]]] = None,
        top_k: int = TOP_K,
        filename: Optional[str] = None,
        user_role: str = "public",
        session_id: Optional[str] = None,
    ) -> AgentQueryResult:
        """
        Thread-safe, stateless request execution returning a self-contained AgentQueryResult.
        Preferred entry point for API backends and concurrent sessions.
        """
        active_scope = filename or getattr(self, "ingested_filename", None)
        if active_scope is None and not self.previously_ingested_files():
            return AgentQueryResult(
                answer="⚠️ No document loaded. Please upload a file first.",
                sources=[],
                citation_error=None,
                trace={},
                cost_info={},
            )

        import time
        start_time = time.perf_counter()
        cost_service = getattr(self, "cost_service", None) or CostService()
        tracker = CostTracker(cost_service)
        ctx_token = _active_cost_tracker.set(tracker)
        effective_session = session_id or f"req_{uuid.uuid4().hex}"

        try:
            graph = self._get_or_create_graph()
            result = graph.run(
                query=query,
                chat_history=chat_history,
                document_scope=active_scope,
                top_k=top_k,
                user_role=user_role,
                session_id=effective_session,
            )
        finally:
            _active_cost_tracker.reset(ctx_token)

        latency = time.perf_counter() - start_time
        cost_info = tracker.finish(latency).to_dict()
        result.cost_info = cost_info
        if result.guardrail_blocked:
            result.sources = []
            result.citation_error = None
        result.trace = dict(result.trace or {})
        result.trace["cost"] = cost_info
        return result

    def ask(
        self,
        query: str,
        chat_history: Optional[List[Tuple[str, str]]] = None,
        top_k: int = TOP_K,
        filename: Optional[str] = None,
        user_role: str = "public",
        session_id: Optional[str] = None,
    ) -> str:
        """Execute question answering via the supervised MultiAgentRAGGraph with guardrails."""
        result = self.ask_result(
            query=query,
            chat_history=chat_history,
            top_k=top_k,
            filename=filename,
            user_role=user_role,
            session_id=session_id,
        )
        self._last_sources = result.sources
        self._last_citation_error = result.citation_error
        self._last_trace = result.trace
        self._last_cost_info = result.cost_info or {}
        return result.answer

    # ── Stream (Stateless Event Stream + Backward-Compatible Wrapper) ──────────

    def stream_events(
        self,
        query: str,
        chat_history: Optional[List[Tuple[str, str]]] = None,
        top_k: int = TOP_K,
        filename: Optional[str] = None,
        user_role: str = "public",
        session_id: Optional[str] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Thread-safe streaming generator yielding structured events:
          - {"event": "token", "data": "<str>"}
          - {"event": "result", "data": AgentQueryResult}
        """
        active_scope = filename or getattr(self, "ingested_filename", None)
        if active_scope is None and not self.previously_ingested_files():
            msg = "⚠️ No document loaded. Please upload a file first."
            yield {"event": "token", "data": msg}
            yield {
                "event": "result",
                "data": AgentQueryResult(answer=msg, sources=[], trace={}, cost_info={}),
            }
            return

        import time
        start_time = time.perf_counter()
        cost_service = getattr(self, "cost_service", None) or CostService()
        tracker = CostTracker(cost_service)
        ctx_token = _active_cost_tracker.set(tracker)
        effective_session = session_id or f"req_{uuid.uuid4().hex}"

        graph = self._get_or_create_graph()
        collected_tokens: List[str] = []
        try:
            for token in graph.stream(
                query=query,
                chat_history=chat_history,
                document_scope=active_scope,
                top_k=top_k,
                user_role=user_role,
                session_id=effective_session,
            ):
                collected_tokens.append(token)
                yield {"event": "token", "data": token}
        finally:
            _active_cost_tracker.reset(ctx_token)
            latency = time.perf_counter() - start_time
            cost_info = tracker.finish(latency).to_dict()

        if hasattr(graph, "get_session_result"):
            result = graph.get_session_result(effective_session)
        else:
            result = getattr(graph, "_last_result", None) or AgentQueryResult(
                answer="".join(collected_tokens)
            )

        if result.guardrail_blocked:
            result.sources = []
            result.citation_error = None
        result.cost_info = cost_info
        result.trace = dict(result.trace or {})
        result.trace["cost"] = cost_info
        yield {"event": "result", "data": result}

    def stream(
        self,
        query: str,
        chat_history: Optional[List[Tuple[str, str]]] = None,
        top_k: int = TOP_K,
        filename: Optional[str] = None,
        user_role: str = "public",
        session_id: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Stream the response token-by-token via the MultiAgentRAGGraph with guardrails."""
        for evt in self.stream_events(
            query=query,
            chat_history=chat_history,
            top_k=top_k,
            filename=filename,
            user_role=user_role,
            session_id=session_id,
        ):
            if evt["event"] == "token":
                yield evt["data"]
            elif evt["event"] == "result":
                res: AgentQueryResult = evt["data"]
                self._last_sources = res.sources
                self._last_citation_error = res.citation_error
                self._last_trace = res.trace
                self._last_cost_info = res.cost_info or {}

    def summarize_document(self, filename: Optional[str] = None, user_role: str = "public") -> str:
        """
        Generate a complete whole-document executive summary using Hierarchical Map-Reduce.
        """
        target_filename = filename or getattr(self, "ingested_filename", None)
        if not target_filename:
            files = self.previously_ingested_files()
            if files:
                target_filename = files[0]
            else:
                return "⚠️ No document loaded. Please upload a file first."

        forbidden = AccessControlGuardrail.validate_document_clearance(target_filename, user_role)
        if forbidden:
            return forbidden

        graph = self._get_or_create_graph()
        summary_agent = getattr(graph, "summary_agent", None)
        if summary_agent:
            return summary_agent.summarize_document(target_filename)

        return self.ask(
            f"Provide a comprehensive full document summary of {target_filename}",
            filename=target_filename,
            user_role=user_role,
        )


    # ── Sources & Trace ────────────────────────────────────────────────────────

    def get_last_sources(self) -> List[dict]:
        """Return source chunks used in the last query."""
        return getattr(self, "_last_sources", [])

    def get_last_trace(self) -> dict:
        """Return multi-agent execution trace of the last query."""
        return getattr(self, "_last_trace", {})

    def get_last_citation_error(self) -> Optional[str]:
        """Return citation validation feedback for the last generated answer."""
        return getattr(self, "_last_citation_error", None)

    def get_last_cost_info(self) -> dict:
        """Return financial cost, token counts, and latency of the last query."""
        return getattr(self, "_last_cost_info", {})

    # ── Utility ───────────────────────────────────────────────────────────────

    def previously_ingested_files(self, user_role: Optional[str] = None) -> List[str]:
        """Return filenames stored in ChromaDB, optionally filtered by user role permissions."""
        vs = getattr(self, "vectorstore", None)
        all_files = vs.list_files() if vs and hasattr(vs, "list_files") else []
        if user_role:
            return AccessControlGuardrail.get_allowed_filenames_for_role(all_files, user_role)
        return all_files

    def list_documents_metadata(self, user_role: str = "public") -> List[Dict[str, Any]]:
        """
        Return role-authorized document metadata (filename, department, classification, chunk_count)
        so API and UI layers never import RBAC or VectorStore internals directly.
        """
        vs = getattr(self, "vectorstore", None)
        allowed_files = self.previously_ingested_files(user_role=user_role)
        records: List[Dict[str, Any]] = []
        for fname in allowed_files:
            rec = AccessControlGuardrail.get_document_record(fname)
            chunks = vs.chunk_count(fname) if vs and hasattr(vs, "chunk_count") else 0
            records.append(
                {
                    "filename": fname,
                    "department": rec.get("department", "general"),
                    "classification": rec.get("classification", "public"),
                    "chunk_count": chunks,
                }
            )
        return records


    # ── Test & Backward Compatibility Delegations ──────────────────────────────

    def _build_messages(
        self,
        query: str,
        chat_history: Optional[List[Tuple[str, str]]] = None,
        top_k: int = TOP_K,
        filename: Optional[str] = None,
    ) -> Tuple[list, List[dict], Optional[str]]:
        from src.agents.writer_agent import WriterAgent

        self._last_citation_error = None
        history = (chat_history or [])[-MAX_HISTORY_TURNS:]
        summary_mode, summary_target = self._detect_summary_intent(query)
        target_filename = filename or getattr(self, "ingested_filename", None)

        if summary_mode == "full_doc" and target_filename:
            results = self.vectorstore.query_by_pages(
                filename=target_filename,
                start_page=1,
                end_page=18,
                max_chunks=10,
            )
        elif summary_mode == "section" and summary_target and target_filename:
            results = self.vectorstore.query_by_section(
                filename=target_filename,
                section_keyword=summary_target,
                max_chunks=10,
            )
            if not results:
                results = self.vectorstore.query(
                    query_text=f"Summary of {summary_target}",
                    filename=target_filename,
                    top_k=top_k,
                )
        else:
            recent_history_for_search = (chat_history or [])[-2:]
            retrieval_query = (
                self._reformulate_query(query, recent_history_for_search)
                if recent_history_for_search
                else self._expand_legal_exclusion_query(query)
            )
            scope = filename or getattr(self, "ingested_filename", None)
            if scope:
                results = self.vectorstore.query(
                    query_text=retrieval_query,
                    filename=scope,
                    top_k=top_k,
                )
            else:
                results = self.vectorstore.query_all(
                    query_text=retrieval_query,
                    top_k=top_k,
                )

        context, results = WriterAgent.build_context_and_evidence(
            results,
            default_filename=target_filename,
            max_context_chars=60000,
        )
        self._last_sources = results
        document_scope = target_filename or "all stored documents"
        messages = WriterAgent.build_messages(
            query=query,
            chat_history=history,
            results=results,
            context=context,
            document_scope=document_scope,
        )

        has_table_results = any(
            result.get("content_type") == "table" for result in results
        )
        if has_table_results and self._has_table_aggregation_keyword(query):
            if self._has_explicit_table_aggregation_intent(query, results):
                table_answer = self._try_table_aggregation(query, results)
            else:
                table_answer = self._try_table_cell_lookup(query, results)
        else:
            table_answer = self._try_table_cell_lookup(query, results)

        return messages, results, table_answer

    @staticmethod
    def _normalize_table_text(value: str) -> str:
        return TableService.normalize_table_text(value)

    @staticmethod
    def _is_numeric_table_value(value: str) -> bool:
        return TableService.is_numeric_table_value(value)

    @staticmethod
    def _aggregation_operation(query: str) -> Optional[str]:
        return TableService.aggregation_operation(query)

    @classmethod
    def _has_table_aggregation_keyword(cls, query: str) -> bool:
        return TableService.has_table_aggregation_keyword(query)

    @classmethod
    def _has_explicit_table_aggregation_intent(cls, query: str, results: List[dict]) -> bool:
        return TableService.has_explicit_table_aggregation_intent(query, results)

    @staticmethod
    def _table_decimal(value: str):
        return TableService.table_decimal(value)

    @staticmethod
    def _format_decimal(value):
        return TableService.format_decimal(value)

    @classmethod
    def _format_fraction(cls, value):
        return TableService.format_fraction(value)

    def _try_table_aggregation(self, query: str, results: List[dict]) -> Optional[str]:
        svc = getattr(self, "table_service", None) or TableService()
        return svc.try_table_aggregation(query, results)

    def _try_table_cell_lookup(self, query: str, results: List[dict]) -> Optional[str]:
        svc = getattr(self, "table_service", None) or TableService()
        return svc.try_table_cell_lookup(query, results)

    @staticmethod
    def _normalize_citations(answer: str, results: List[dict]) -> str:
        return CitationService.normalize_citations(answer, results)

    @classmethod
    def _citation_validation_error(cls, answer: str, results: List[dict]) -> Optional[str]:
        return CitationService.citation_validation_error(answer, results)

    @classmethod
    def _format_source_references(cls, results: List[dict]) -> str:
        return CitationService.format_source_references(results)

    @classmethod
    def _cited_excerpt_fallback(cls, results: List[dict]) -> Optional[str]:
        return CitationService.cited_excerpt_fallback(results)

    @staticmethod
    def _expand_legal_exclusion_query(query: str) -> str:
        from src.agents.planner_agent import PlannerAgent
        return PlannerAgent.expand_legal_exclusion_query(query)

    @staticmethod
    def _detect_summary_intent(query: str) -> Tuple[str, Optional[str]]:
        from src.agents.planner_agent import PlannerAgent
        return PlannerAgent.detect_summary_intent(query)

    @staticmethod
    def _needs_reformulation(query: str) -> bool:
        from src.agents.planner_agent import PlannerAgent
        return PlannerAgent.needs_reformulation(query)

    def _reformulate_query(self, query: str, chat_history: List[Tuple[str, str]]) -> str:
        from src.agents.planner_agent import PlannerAgent
        invoker = getattr(self, "_invoke_llm", None)
        return PlannerAgent(llm_invoker=invoker).reformulate_query(query, chat_history)


# Backward-compatibility alias
RAGPipeline = ChatService

