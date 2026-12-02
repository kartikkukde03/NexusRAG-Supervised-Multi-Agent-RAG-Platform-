"""
src/core/ports.py

Hexagonal Architecture Ports (Python Protocols).
Agents and services depend on these behavioral contracts rather than concrete
implementations (ChromaDB, SQLite, Postgres/pgvector, Gemini, Groq).

Swapping storage or LLM providers only requires implementing a new adapter
that satisfies these protocols—zero changes to agent logic.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class VectorStorePort(Protocol):
    """Contract for document persistence and hybrid retrieval backends."""

    def query(self, query_text: str, filename: str, top_k: int) -> List[Dict[str, Any]]: ...

    def query_all(self, query_text: str, top_k: int) -> List[Dict[str, Any]]: ...

    def query_by_pages(
        self, filename: str, start_page: int, end_page: int, max_chunks: int
    ) -> List[Dict[str, Any]]: ...

    def query_by_section(
        self, filename: str, section_keyword: str, max_chunks: int
    ) -> List[Dict[str, Any]]: ...

    def list_files(self) -> List[str]: ...

    def chunk_count(self, filename: Optional[str] = None) -> int: ...

    def build_from_documents(self, documents: List[Any], filename: str = "") -> int: ...


@runtime_checkable
class GuardrailPort(Protocol):
    """Contract for input/output safety, PII redaction, and RBAC validation."""

    def audit_input(
        self,
        query: str,
        user_role: str = "public",
        document_scope: Optional[str] = None,
        llm_invoker: Optional[Callable[[list], str]] = None,
    ) -> Tuple[str, Optional[str]]: ...

    def audit_output(self, answer: str, add_disclaimer: bool = True) -> str: ...


@runtime_checkable
class RBACRegistryPort(Protocol):
    """Contract for document clearance registration and role-based filtering."""

    @classmethod
    def register_document(
        cls,
        filename: str,
        classification: Optional[str] = None,
        department: Optional[str] = None,
        allowed_roles: Optional[List[str]] = None,
    ) -> str: ...

    @classmethod
    def validate_document_clearance(
        cls, document_name: Optional[str], user_role: str
    ) -> Optional[str]: ...

    @classmethod
    def get_allowed_filenames_for_role(
        cls, all_filenames: List[str], user_role: str
    ) -> List[str]: ...

    @classmethod
    def get_document_record(cls, filename: str) -> Dict[str, Any]: ...

