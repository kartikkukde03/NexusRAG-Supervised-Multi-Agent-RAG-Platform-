"""
api/middleware.py

Production HTTP middleware for NexusRAG FastAPI gateway:
  1. Request ID assignment (`X-Request-ID`) for end-to-end log tracing
  2. Structured request latency logging
  3. Thread-safe sliding-window rate limiting on LLM & ingestion routes
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("nexusrag.api")


class SlidingWindowRateLimiter:
    """In-memory per-client-IP sliding window limiter (60-second window)."""

    def __init__(self, max_requests_per_minute: int = 60):
        self.max_rpm = max(0, max_requests_per_minute)
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        if self.max_rpm <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_rpm:
                retry_after = max(1, int(60.0 - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class RequestContextMiddleware:
    """
    Pure ASGI middleware (no body buffering on large file uploads or SSE streams):
      - Attaches X-Request-ID
      - Enforces sliding-window rate limits per session/forwarded IP on heavy routes
      - Logs request duration
    """

    RATE_LIMITED_PREFIXES = ("/api/v1/chat", "/api/v1/documents/ingest")

    def __init__(self, app: ASGIApp, rate_limit_rpm: int = 60):
        self.app = app
        self.limiter = SlidingWindowRateLimiter(max_requests_per_minute=rate_limit_rpm)

    @staticmethod
    def _client_rate_key(scope: Scope, headers: Headers) -> str:
        session_id = headers.get("x-session-id")
        if session_id:
            return f"sess:{session_id.strip()}"
        forwarded = headers.get("x-forwarded-for")
        if forwarded:
            first_ip = forwarded.split(",", 1)[0].strip()
            if first_ip:
                return f"ip:{first_ip}"
        client = scope.get("client")
        if client and client[0]:
            return f"ip:{client[0]}"
        return "unknown"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = headers.get("x-request-id") or uuid.uuid4().hex[:12]
        scope.setdefault("state", {})["request_id"] = request_id
        start = time.perf_counter()

        path = scope.get("path", "")
        method = scope.get("method", "GET")
        if any(path.startswith(prefix) for prefix in self.RATE_LIMITED_PREFIXES):
            rate_key = self._client_rate_key(scope, headers)
            allowed, retry_after = self.limiter.allow(rate_key)
            if not allowed:
                response = JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded. Please wait before sending more requests.",
                        "request_id": request_id,
                    },
                    headers={
                        "Retry-After": str(retry_after),
                        "X-Request-ID": request_id,
                    },
                )
                await response(scope, receive, send)
                return

        status_code = 500

        async def _send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message.get("status", 200)
                mutable_headers = MutableHeaders(scope=message)
                mutable_headers["X-Request-ID"] = request_id
            await send(message)

        await self.app(scope, receive, _send_wrapper)
        duration_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
            request_id,
            method,
            path,
            status_code,
            duration_ms,
        )

