"""
backend/src/services/postgres_db.py

Shared PostgreSQL / Supabase connection helper for vector store, RBAC registry,
and cached whole-document summaries.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Optional

from src.config import get_settings


def normalize_database_url(url: str) -> str:
    """Ensure Supabase URIs include sslmode=require for TLS connections."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    if "supabase" in cleaned.lower() and "sslmode=" not in cleaned.lower():
        sep = "&" if "?" in cleaned else "?"
        cleaned = f"{cleaned}{sep}sslmode=require"
    return cleaned


def resolve_postgres_url(explicit_url: Optional[str] = None) -> Optional[str]:
    """
    Return the Postgres DSN when Postgres/Supabase backend is active;
    returns None when running in local Chroma/SQLite mode.
    """
    if explicit_url:
        return normalize_database_url(explicit_url)

    settings = get_settings()
    if settings.is_postgres_backend():
        return settings.resolved_database_url()

    env_backend = os.getenv("STORAGE_BACKEND", "").strip().lower()
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_backend in {"postgres", "postgresql", "supabase"} and env_url:
        return normalize_database_url(env_url)
    return None


@contextmanager
def pg_connection(dsn: Optional[str] = None) -> Iterator[object]:
    """
    Context-managed psycopg2 connection with automatic commit/rollback and close.
    Designed to work cleanly behind Supabase Session & Transaction Poolers.
    """
    import psycopg2

    resolved = normalize_database_url(dsn or resolve_postgres_url() or "")
    if not resolved:
        raise ValueError("DATABASE_URL is required when STORAGE_BACKEND=postgres/supabase.")

    conn = psycopg2.connect(resolved, connect_timeout=15)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

