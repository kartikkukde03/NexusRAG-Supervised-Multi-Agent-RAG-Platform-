"""
api/schemas.py

Versioned Pydantic v2 contracts for the NexusRAG REST & SSE API (/api/v1).
Both Streamlit (today) and React / Next.js (future) depend on these exact shapes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question or summary request.")
    chat_history: List[Tuple[str, str]] = Field(
        default_factory=list,
        description="Prior [(user, assistant), ...] turns for conversational context.",
    )
    document_scope: Optional[str] = Field(
        default=None,
        description="Optional single filename to scope retrieval; None searches all authorized files.",
    )
    top_k: int = Field(default=7, ge=1, le=25, description="Maximum chunks to retrieve.")
    session_id: Optional[str] = Field(
        default=None,
        description="Client session identifier for isolated LangGraph checkpoint memory.",
    )


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    trace: Dict[str, Any] = Field(default_factory=dict)
    cost_info: Dict[str, Any] = Field(default_factory=dict)
    citation_error: Optional[str] = None
    guardrail_blocked: bool = False
    is_table_result: bool = False
    session_id: Optional[str] = None


class DocumentInfo(BaseModel):
    filename: str
    department: str = "general"
    classification: str = "public"
    chunk_count: int = 0


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo] = Field(default_factory=list)


class DocumentUploadResponse(BaseModel):
    filename: str
    chunk_count: int
    classification: str
    department: str


class IngestionJobResponse(BaseModel):
    job_id: str
    filename: str
    status: str  # "queued" | "processing" | "completed" | "failed"
    classification: str = "public"
    department: str = "general"
    chunk_count: int = 0
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    ready: bool
    documents_indexed: int = 0

