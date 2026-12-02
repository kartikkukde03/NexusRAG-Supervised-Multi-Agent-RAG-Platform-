"""
src/config.py

Centralized application settings loaded once from environment variables / `.env`.
Prevents model names, chunking parameters, feature flags, and deployment URLs
from drifting across UI, agents, retrieval, and API layers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, environment-driven configuration for NexusRAG."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM Providers ──────────────────────────────────────────────────────────
    gemini_api_key: str = ""
    groq_api_key: str = ""
    llm_primary_model: str = "gemini-flash-lite-latest"
    llm_fallback_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.2
    llm_max_retries: int = 2

    # ── Retrieval & Chunking ───────────────────────────────────────────────────
    embedding_provider: str = "local"  # "local" (SentenceTransformer) | "gemini" (API, low-RAM)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    embedding_dim: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 10
    max_history_turns: int = 10
    vector_store_dir: str = "data/vector_store"
    storage_backend: str = "chroma"   # "chroma" | "postgres" | "supabase"
    database_url: str = ""            # PostgreSQL / Supabase connection URI

    # ── Orchestration & Guardrail Flags ────────────────────────────────────────
    enable_multiagent: bool = True
    enable_guardrails: bool = True
    enable_semantic_guardrail: bool = True
    enable_nemo_guardrails: bool = False
    enable_evidence_analyst: bool = False

    # ── Cost & Currency Accounting ─────────────────────────────────────────────
    server_hourly_rate_usd: float = 0.05
    usd_to_inr_rate: float = 85.0

    # ── API Gateway & Production Hardening ─────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"
    allowed_origins: str = "http://localhost:3000,http://localhost:8501"
    api_auth_secret: str = ""  # Optional shared key for service-to-service / gateway auth
    rate_limit_rpm: int = 60   # Max requests per minute per client IP on chat/ingest
    max_upload_mb: int = 50    # Max uploaded file size in MB

    def cors_origins_list(self) -> List[str]:
        """Parse comma-separated CORS origins cleanly for FastAPI."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    def is_postgres_backend(self) -> bool:
        """Return True when configured to use PostgreSQL / Supabase pgvector."""
        backend = (self.storage_backend or "chroma").strip().lower()
        return backend in {"postgres", "postgresql", "supabase"} and bool(self.database_url.strip())

    def resolved_database_url(self) -> str:
        """Return Postgres DSN, automatically enforcing sslmode=require for Supabase."""
        url = (self.database_url or "").strip()
        if not url:
            return ""
        if "supabase" in url.lower() and "sslmode=" not in url.lower():
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}sslmode=require"
        return url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()

