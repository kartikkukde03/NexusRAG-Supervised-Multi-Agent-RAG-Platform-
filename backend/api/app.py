"""
api/app.py

FastAPI Backend Gateway for NexusRAG.
Decouples the multi-agent RAG engine from any specific frontend (Streamlit today,
React / Next.js tomorrow) via versioned REST endpoints and Server-Sent Events (SSE).
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import queue
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from api.dependencies import get_chat_service, resolve_user_role
from api.middleware import RequestContextMiddleware
from api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
    HealthResponse,
    IngestionJobResponse,
)
from src.agents.contracts import AgentQueryResult
from src.chat_service import ChatService
from src.config import get_settings

ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt", ".json"}
MAX_TRACKED_JOBS = 100


def _sse_frame(event: str, payload: object) -> str:
    """Format a standard Server-Sent Events (SSE) frame."""
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


async def _save_validated_upload(
    file: UploadFile,
    user_role: str,
    classification: Optional[str],
    max_upload_mb: int,
) -> tuple[str, str]:
    """Validate upload RBAC, extension, and size while streaming bytes to a temp file."""
    if user_role in {"public", "guest"} and classification == "confidential":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient role privileges to ingest confidential documents.",
        )

    filename = os.path.basename(file.filename or "uploaded.pdf")
    suffix = os.path.splitext(filename)[1].lower() or ".pdf"
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}",
        )

    max_bytes = max_upload_mb * 1024 * 1024
    total_bytes = 0
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds {max_upload_mb} MB upload limit.",
                    )
                tmp.write(chunk)
        return filename, tmp_path
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def create_app(
    chat_service: Optional[ChatService] = None,
    rate_limit_rpm: Optional[int] = None,
) -> FastAPI:
    """
    Application factory.
    Accepts an optional pre-built ChatService (useful for fast, mocked API tests).
    """
    settings = get_settings()
    effective_rpm = settings.rate_limit_rpm if rate_limit_rpm is None else rate_limit_rpm

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if chat_service is not None:
            app.state.chat_service = chat_service
        else:
            app.state.chat_service = await run_in_threadpool(ChatService, settings=settings)
        yield

    app = FastAPI(
        title="NexusRAG Multi-Agent API",
        version="1.0.0",
        description="Stateless FastAPI + SSE gateway for NexusRAG multi-agent RAG.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestContextMiddleware, rate_limit_rpm=effective_rpm)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error", "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )

    # ── Health & Readiness ─────────────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health_check(request: Request) -> HealthResponse:
        ready = getattr(request.app.state, "chat_service", None) is not None
        return HealthResponse(status="ok", ready=ready, documents_indexed=0)

    @app.get("/ready", response_model=HealthResponse, tags=["ops"])
    def readiness_check(service: ChatService = Depends(get_chat_service)) -> HealthResponse:
        files = service.previously_ingested_files()
        return HealthResponse(status="ready", ready=True, documents_indexed=len(files))

    # ── Documents & Ingestion ──────────────────────────────────────────────────

    @app.get("/api/v1/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents(
        user_role: str = Depends(resolve_user_role),
        service: ChatService = Depends(get_chat_service),
    ) -> DocumentListResponse:
        records = service.list_documents_metadata(user_role=user_role)
        return DocumentListResponse(documents=[DocumentInfo(**rec) for rec in records])

    ingest_jobs: dict[str, dict] = {}
    jobs_lock = threading.Lock()
    ingest_semaphore = threading.Semaphore(1)

    @app.post(
        "/api/v1/documents/ingest",
        response_model=DocumentUploadResponse,
        tags=["documents"],
    )
    async def ingest_document(
        file: UploadFile = File(...),
        classification: Optional[str] = Form(default=None),
        department: Optional[str] = Form(default=None),
        user_role: str = Depends(resolve_user_role),
        service: ChatService = Depends(get_chat_service),
    ) -> DocumentUploadResponse:
        filename, tmp_path = await _save_validated_upload(
            file, user_role, classification, settings.max_upload_mb
        )
        try:
            chunk_count = await run_in_threadpool(
                service.ingest,
                tmp_path,
                filename,
                classification,
                department,
            )
            records = {
                r["filename"]: r for r in service.list_documents_metadata(user_role="admin")
            }
            rec = records.get(filename, {})
            return DocumentUploadResponse(
                filename=filename,
                chunk_count=chunk_count,
                classification=rec.get("classification", classification or "public"),
                department=rec.get("department", department or "general"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @app.post(
        "/api/v1/documents/ingest/async",
        response_model=IngestionJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["documents"],
    )
    async def ingest_document_async(
        file: UploadFile = File(...),
        classification: Optional[str] = Form(default=None),
        department: Optional[str] = Form(default=None),
        user_role: str = Depends(resolve_user_role),
        service: ChatService = Depends(get_chat_service),
    ) -> IngestionJobResponse:
        """Accept file upload immediately and run chunking/embedding in a background thread."""
        filename, tmp_path = await _save_validated_upload(
            file, user_role, classification, settings.max_upload_mb
        )
        job_id = uuid.uuid4().hex[:16]
        job_record = {
            "job_id": job_id,
            "filename": filename,
            "status": "queued",
            "classification": classification or "public",
            "department": department or "general",
            "chunk_count": 0,
            "error": None,
        }
        with jobs_lock:
            if len(ingest_jobs) >= MAX_TRACKED_JOBS:
                oldest_key = next(iter(ingest_jobs))
                ingest_jobs.pop(oldest_key, None)
            ingest_jobs[job_id] = job_record

        def _run_job() -> None:
            try:
                with ingest_semaphore:
                    with jobs_lock:
                        ingest_jobs[job_id]["status"] = "processing"
                    count = service.ingest(
                        tmp_path,
                        filename=filename,
                        classification=classification,
                        department=department,
                    )
                    records = {
                        r["filename"]: r for r in service.list_documents_metadata(user_role="admin")
                    }
                    rec = records.get(filename, {})
                    with jobs_lock:
                        ingest_jobs[job_id].update(
                            {
                                "status": "completed",
                                "chunk_count": count,
                                "classification": rec.get("classification", classification or "public"),
                                "department": rec.get("department", department or "general"),
                            }
                        )
            except Exception as exc:
                with jobs_lock:
                    ingest_jobs[job_id].update({"status": "failed", "error": str(exc)})
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                gc.collect()

        threading.Thread(target=_run_job, daemon=True).start()
        return IngestionJobResponse(**job_record)

    @app.get(
        "/api/v1/documents/jobs/{job_id}",
        response_model=IngestionJobResponse,
        tags=["documents"],
    )
    def get_ingestion_job(
        job_id: str,
        user_role: str = Depends(resolve_user_role),
    ) -> IngestionJobResponse:
        with jobs_lock:
            rec = ingest_jobs.get(job_id)
            if not rec:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Ingestion job not found.",
                )
            return IngestionJobResponse(**rec)

    # ── Chat (JSON + SSE Streaming) ────────────────────────────────────────────

    @app.post("/api/v1/chat", response_model=ChatResponse, tags=["chat"])
    async def chat(
        payload: ChatRequest,
        user_role: str = Depends(resolve_user_role),
        service: ChatService = Depends(get_chat_service),
    ) -> ChatResponse:
        session_id = payload.session_id or f"sess_{uuid.uuid4().hex}"
        result: AgentQueryResult = await run_in_threadpool(
            service.ask_result,
            query=payload.query,
            chat_history=payload.chat_history,
            top_k=payload.top_k,
            filename=payload.document_scope,
            user_role=user_role,
            session_id=session_id,
        )
        return ChatResponse(
            answer=result.answer,
            sources=result.sources,
            trace=result.trace,
            cost_info=result.cost_info or {},
            citation_error=result.citation_error,
            guardrail_blocked=result.guardrail_blocked,
            is_table_result=result.is_table_result,
            session_id=session_id,
        )

    @app.post("/api/v1/chat/stream", tags=["chat"])
    async def chat_stream(
        payload: ChatRequest,
        user_role: str = Depends(resolve_user_role),
        service: ChatService = Depends(get_chat_service),
    ) -> StreamingResponse:
        session_id = payload.session_id or f"sess_{uuid.uuid4().hex}"
        event_queue: queue.Queue = queue.Queue()
        sentinel = object()

        def _producer() -> None:
            try:
                for evt in service.stream_events(
                    query=payload.query,
                    chat_history=payload.chat_history,
                    top_k=payload.top_k,
                    filename=payload.document_scope,
                    user_role=user_role,
                    session_id=session_id,
                ):
                    event_queue.put(evt)
            except Exception as exc:
                event_queue.put({"event": "error", "data": str(exc)})
            finally:
                event_queue.put(sentinel)

        threading.Thread(target=_producer, daemon=True).start()

        async def _sse_generator() -> AsyncGenerator[str, None]:
            while True:
                item = await asyncio.to_thread(event_queue.get)
                if item is sentinel:
                    yield _sse_frame("done", {"session_id": session_id})
                    break
                ev_type = item.get("event")
                ev_data = item.get("data")
                if ev_type == "token":
                    yield _sse_frame("token", {"token": str(ev_data)})
                elif ev_type == "result":
                    res: AgentQueryResult = ev_data
                    yield _sse_frame(
                        "metadata",
                        {
                            "answer": res.answer,
                            "sources": res.sources,
                            "trace": res.trace,
                            "cost_info": res.cost_info or {},
                            "citation_error": res.citation_error,
                            "guardrail_blocked": res.guardrail_blocked,
                            "is_table_result": res.is_table_result,
                            "session_id": session_id,
                        },
                    )
                elif ev_type == "error":
                    yield _sse_frame("error", {"message": str(ev_data)})

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()

