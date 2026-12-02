"""
api/dependencies.py

Dependency injection seams for FastAPI routes:
  - Singleton ChatService retrieval from app.state
  - Authentication & RBAC role resolution (replace header mode with JWT in production)
"""

from __future__ import annotations

from typing import Optional

from fastapi import Header, HTTPException, Request, status

from src.chat_service import ChatService
from src.config import get_settings

VALID_ROLES = {"public", "guest", "planner", "officer", "hr", "medical", "legal", "admin"}


def get_chat_service(request: Request) -> ChatService:
    """Return the pre-warmed ChatService singleton stored in FastAPI app.state."""
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is still initializing.",
        )
    return service


def resolve_user_role(
    x_user_role: Optional[str] = Header(default="public", alias="X-User-Role"),
    x_api_secret: Optional[str] = Header(default=None, alias="X-API-Secret"),
) -> str:
    """
    Resolve the caller's RBAC clearance role.

    - In local/demo mode (when API_AUTH_SECRET is unset), accepts X-User-Role header
      validated against known roles so Streamlit / dev clients can switch personas.
    - When API_AUTH_SECRET is set, requires matching X-API-Secret (or swap this
      function for JWT token verification when connecting NextAuth / Clerk / Auth0).
    """
    settings = get_settings()
    if settings.api_auth_secret and x_api_secret != settings.api_auth_secret:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API credentials.",
        )

    role = (x_user_role or "public").strip().lower()
    if role not in VALID_ROLES:
        return "public"
    return role

