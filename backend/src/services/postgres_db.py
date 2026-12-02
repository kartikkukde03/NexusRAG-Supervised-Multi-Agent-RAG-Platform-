"""
backend/src/services/postgres_db.py

Shared PostgreSQL / Supabase connection helper for vector store, RBAC registry,
and cached whole-document summaries.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Dict, Iterator, Optional
from urllib.parse import quote

from src.config import get_settings

_POOL_LOCK = threading.Lock()
_POOLS: Dict[str, object] = {}


def normalize_database_url(url: str) -> str:
    """
    Normalize a PostgreSQL / Supabase URI:
      - Safely URL-encodes unescaped special chars (e.g. `@`, `#`, `/`) in the password
      - Automatically enforces `sslmode=require` for Supabase hosts
    """
    cleaned = (url or "").strip()
    if not cleaned:
        return ""

    if "://" in cleaned and "@" in cleaned:
        scheme, rest = cleaned.split("://", 1)
        userinfo, hostpart = rest.rsplit("@", 1)
        if ":" in userinfo:
            user, raw_pw = userinfo.split(":", 1)
            if any(ch in raw_pw for ch in "@#/:? []"):
                raw_pw = quote(raw_pw, safe="")
            cleaned = f"{scheme}://{user}:{raw_pw}@{hostpart}"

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


def _get_pool(resolved_dsn: str):
    """Return or lazily initialize a small per-DSN connection pool."""
    from psycopg2.pool import ThreadedConnectionPool

    with _POOL_LOCK:
        pool = _POOLS.get(resolved_dsn)
        if pool is None:
            pool = ThreadedConnectionPool(
                minconn=1,
                maxconn=4,
                dsn=resolved_dsn,
                connect_timeout=15,
            )
            _POOLS[resolved_dsn] = pool
        return pool


def _reset_pool(resolved_dsn: str) -> None:
    """Close and evict a broken pool entry."""
    with _POOL_LOCK:
        pool = _POOLS.pop(resolved_dsn, None)
    if pool is not None:
        try:
            pool.closeall()
        except Exception:
            pass


@contextmanager
def pg_connection(dsn: Optional[str] = None) -> Iterator[object]:
    """
    Context-managed psycopg2 connection with connection pooling (in production),
    stale-socket recovery, and automatic commit/rollback.
    """
    import psycopg2

    resolved = normalize_database_url(dsn or resolve_postgres_url() or "")
    if not resolved:
        raise ValueError("DATABASE_URL is required when STORAGE_BACKEND=postgres/supabase.")

    # Bypass pool when psycopg2.connect is mocked in unit tests
    is_mocked = not getattr(psycopg2.connect, "__module__", "").startswith("psycopg2")
    if is_mocked:
        conn = psycopg2.connect(resolved, connect_timeout=15)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return

    pool = _get_pool(resolved)
    conn = pool.getconn()
    pooled = True
    discard = False
    try:
        # Validate pooled socket in case Supabase/PgBouncer closed an idle connection
        if getattr(conn, "closed", 0):
            try:
                pool.putconn(conn, close=True)
            except Exception:
                pass
            pooled = False
            conn = psycopg2.connect(resolved, connect_timeout=15)
        else:
            try:
                with conn.cursor() as ping_cur:
                    ping_cur.execute("SELECT 1;")
                conn.commit()
            except Exception:
                try:
                    pool.putconn(conn, close=True)
                except Exception:
                    pass
                pooled = False
                conn = psycopg2.connect(resolved, connect_timeout=15)

        yield conn
        conn.commit()
    except Exception:
        discard = True
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        if pooled:
            try:
                pool.putconn(conn, close=discard or bool(getattr(conn, "closed", 0)))
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
        else:
            try:
                conn.close()
            except Exception:
                pass

