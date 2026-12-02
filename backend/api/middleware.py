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

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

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


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach X-Request-ID, enforce rate limits on heavy endpoints, and log latency."""

    RATE_LIMITED_PREFIXES = ("/api/v1/chat", "/api/v1/documents/ingest")

    def __init__(self, app, rate_limit_rpm: int = 60):
        super().__init__(app)
        self.limiter = SlidingWindowRateLimiter(max_requests_per_minute=rate_limit_rpm)

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        start = time.perf_counter()

        path = request.url.path
        if any(path.startswith(prefix) for prefix in self.RATE_LIMITED_PREFIXES):
            client_ip = request.client.host if request.client else "unknown"
            allowed, retry_after = self.limiter.allow(client_ip)
            if not allowed:
                return JSONResponse(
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

        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
            request_id,
            request.method,
            path,
            response.status_code,
            duration_ms,
        )
        return response

