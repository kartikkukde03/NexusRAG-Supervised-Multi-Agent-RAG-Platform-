"""
api/client.py

Frontend-agnostic Python SDK for talking to the NexusRAG FastAPI Gateway.
Provides:
  - HttpBackendClient: Calls FastAPI REST & SSE endpoints over HTTP (`httpx`).
  - LocalBackendClient: In-process fallback implementing the identical interface
    when running Streamlit standalone without a separate Uvicorn process.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Generator, List, Optional, Tuple

import httpx


class HttpBackendClient:
    """HTTP + SSE client for the NexusRAG FastAPI backend."""

    mode_label = "🔌 API Gateway (FastAPI)"

    def __init__(
        self,
        base_url: str,
        api_secret: str = "",
        timeout_seconds: float = 180.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_secret = api_secret
        self.timeout_seconds = timeout_seconds

    def _headers(self, user_role: str, session_id: Optional[str] = None) -> Dict[str, str]:
        headers = {"X-User-Role": user_role}
        if self.api_secret:
            headers["X-API-Secret"] = self.api_secret
        if session_id:
            headers["X-Session-ID"] = session_id
        return headers

    def health_check(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/health", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    def list_documents(self, user_role: str) -> List[Dict[str, Any]]:
        resp = httpx.get(
            f"{self.base_url}/api/v1/documents",
            headers=self._headers(user_role),
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json().get("documents", [])

    def ingest_file(
        self,
        file_bytes: bytes,
        filename: str,
        classification: Optional[str],
        department: Optional[str],
        user_role: str,
        status_callback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        import time

        files = {"file": (filename, file_bytes)}
        data: Dict[str, str] = {}
        if classification:
            data["classification"] = classification
        if department:
            data["department"] = department

        upload_timeout = httpx.Timeout(
            connect=30.0,
            read=self.timeout_seconds,
            write=self.timeout_seconds,
            pool=30.0,
        )

        # Prefer non-blocking async ingestion + polling so large PDFs never hit proxy timeouts
        async_resp = httpx.post(
            f"{self.base_url}/api/v1/documents/ingest/async",
            headers=self._headers(user_role),
            files=files,
            data=data,
            timeout=upload_timeout,
        )
        if async_resp.status_code == 404:
            sync_resp = httpx.post(
                f"{self.base_url}/api/v1/documents/ingest",
                headers=self._headers(user_role),
                files={"file": (filename, file_bytes)},
                data=data,
                timeout=upload_timeout,
            )
            sync_resp.raise_for_status()
            return sync_resp.json()

        async_resp.raise_for_status()
        job = async_resp.json()
        job_id = job["job_id"]

        deadline = time.monotonic() + 600.0
        transient_failures = 0
        while time.monotonic() < deadline:
            time.sleep(2.5)
            try:
                poll = httpx.get(
                    f"{self.base_url}/api/v1/documents/jobs/{job_id}",
                    headers=self._headers(user_role),
                    timeout=45.0,
                )
                poll.raise_for_status()
                transient_failures = 0
            except (httpx.TimeoutException, httpx.TransportError):
                transient_failures += 1
                if transient_failures >= 5:
                    raise
                continue

            job_state = poll.json()
            status_val = job_state.get("status")
            if status_callback is not None and status_val:
                try:
                    status_callback(status_val)
                except Exception:
                    pass
            if status_val == "completed":
                return job_state
            if status_val == "failed":
                raise RuntimeError(job_state.get("error") or "Document ingestion failed.")

        raise TimeoutError("Document ingestion timed out after 10 minutes.")

    def stream_chat(
        self,
        query: str,
        chat_history: List[Tuple[str, str]],
        top_k: int,
        document_scope: Optional[str],
        user_role: str,
        session_id: str,
    ) -> Generator[Dict[str, Any], None, None]:
        """Yield parsed SSE events: {'event': 'token'|'metadata'|'error', 'data': ...}."""
        payload = {
            "query": query,
            "chat_history": chat_history,
            "top_k": top_k,
            "document_scope": document_scope,
            "session_id": session_id,
        }
        with httpx.stream(
            "POST",
            f"{self.base_url}/api/v1/chat/stream",
            headers=self._headers(user_role, session_id=session_id),
            json=payload,
            timeout=self.timeout_seconds,
        ) as response:
            response.raise_for_status()
            current_event = "message"
            for raw_line in response.iter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                elif line.startswith("data:"):
                    data_str = line[5:].strip()
                    try:
                        parsed = json.loads(data_str)
                    except json.JSONDecodeError:
                        parsed = {"raw": data_str}
                    yield {"event": current_event, "data": parsed}


class LocalBackendClient:
    """
    In-process adapter exposing the identical contract as HttpBackendClient.
    Allows running `streamlit run streamlit_app.py` standalone without Uvicorn.
    """

    mode_label = "⚡ Local Embedded Engine"

    def __init__(self):
        import sys
        from pathlib import Path

        backend_dir = str(Path(__file__).resolve().parents[2] / "backend")
        if backend_dir not in sys.path and os.path.isdir(backend_dir):
            sys.path.insert(0, backend_dir)

        from src.chat_service import ChatService
        from src.config import get_settings

        self._service = ChatService(settings=get_settings())

    def list_documents(self, user_role: str) -> List[Dict[str, Any]]:
        return self._service.list_documents_metadata(user_role=user_role)

    def ingest_file(
        self,
        file_bytes: bytes,
        filename: str,
        classification: Optional[str],
        department: Optional[str],
        user_role: str,
        status_callback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if status_callback is not None:
            try:
                status_callback("processing")
            except Exception:
                pass
        suffix = os.path.splitext(filename)[1] or ".pdf"
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            chunk_count = self._service.ingest(
                tmp_path,
                filename=filename,
                classification=classification,
                department=department,
            )
            return {
                "filename": filename,
                "chunk_count": chunk_count,
                "classification": classification or "public",
                "department": department or "general",
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def stream_chat(
        self,
        query: str,
        chat_history: List[Tuple[str, str]],
        top_k: int,
        document_scope: Optional[str],
        user_role: str,
        session_id: str,
    ) -> Generator[Dict[str, Any], None, None]:
        for evt in self._service.stream_events(
            query=query,
            chat_history=chat_history,
            top_k=top_k,
            filename=document_scope,
            user_role=user_role,
            session_id=session_id,
        ):
            if evt["event"] == "token":
                yield {"event": "token", "data": {"token": evt["data"]}}
            elif evt["event"] == "result":
                res = evt["data"]
                yield {
                    "event": "metadata",
                    "data": {
                        "answer": res.answer,
                        "sources": res.sources,
                        "trace": res.trace,
                        "cost_info": res.cost_info or {},
                        "citation_error": res.citation_error,
                        "guardrail_blocked": res.guardrail_blocked,
                        "is_table_result": res.is_table_result,
                        "session_id": session_id,
                    },
                }


def _get_config_value(key: str, default: str = "") -> str:
    """Read config from env vars first, then Streamlit Cloud secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def resolve_backend_client():
    """
    Prefer the FastAPI gateway if running or explicitly forced via USE_API_BACKEND=true;
    otherwise fall back seamlessly to LocalBackendClient for standalone dev.
    """
    api_url = _get_config_value("API_BASE_URL", "http://localhost:8000")
    api_secret = _get_config_value("API_AUTH_SECRET", "")
    force_api = _get_config_value("USE_API_BACKEND", "").lower() in {"1", "true", "yes"}

    http_client = HttpBackendClient(base_url=api_url, api_secret=api_secret)
    if force_api or http_client.health_check():
        return http_client
    return LocalBackendClient()

