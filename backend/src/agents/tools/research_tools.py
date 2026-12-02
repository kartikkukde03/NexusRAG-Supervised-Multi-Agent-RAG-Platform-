"""
src/agents/tools/research_tools.py

Dedicated @tool definitions exposed exclusively to ResearchAgent.

Tools (per architecture_plan.md):
  - search_documents    — hybrid vector + BM25 retrieval
  - get_page_range      — retrieve chunks from a page range
  - get_section         — retrieve chunks by section/chapter keyword
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional
from langchain_core.tools import tool
from src.guardrails.nemo_guardrail import AccessControlGuardrail


def _call_with_role(fn: Callable[..., Any], user_role: str, **kwargs: Any) -> Any:
    """Pass user_role only when the underlying vectorstore method accepts it (preserves test doubles)."""
    try:
        params = inspect.signature(fn).parameters
        if "user_role" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs["user_role"] = user_role
    except (TypeError, ValueError):
        pass
    return fn(**kwargs)


def create_research_tools(vectorstore: Any) -> List[Any]:
    """
    Creates and returns standard LangChain @tool definitions exposed
    specifically to the ResearchAgent for document exploration.
    """

    @tool
    def search_documents(
        query: str,
        document_scope: Optional[str] = None,
        top_k: int = 10,
        user_role: str = "public",
    ) -> List[Dict[str, Any]]:
        """
        Search document text using hybrid vector and keyword retrieval.

        Args:
            query: The search phrase or question.
            document_scope: Optional filename to restrict search to a specific document.
            top_k: Number of chunks to retrieve.
            user_role: Role clearance tier of the querying user.
        """
        if document_scope:
            if AccessControlGuardrail.validate_document_clearance(document_scope, user_role):
                return []
            res = _call_with_role(
                vectorstore.query,
                user_role,
                query_text=query,
                filename=document_scope,
                top_k=top_k,
            )
        else:
            res = _call_with_role(
                vectorstore.query_all,
                user_role,
                query_text=query,
                top_k=top_k,
            )
        return AccessControlGuardrail.sanitize_retrieved_evidence(res, user_role)

    @tool
    def get_page_range(
        filename: str,
        start_page: int = 1,
        end_page: Optional[int] = None,
        max_chunks: int = 10,
        user_role: str = "public",
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks from a specific page range of a document.

        Args:
            filename: Target document name.
            start_page: Starting page number (inclusive).
            end_page: Ending page number (inclusive). Defaults to document page count.
            max_chunks: Maximum chunks to return.
            user_role: Role clearance tier of the querying user.
        """
        if AccessControlGuardrail.validate_document_clearance(filename, user_role):
            return []
        end_p = end_page
        if end_p is None:
            if hasattr(vectorstore, "get_document_outline"):
                try:
                    end_p = _call_with_role(
                        vectorstore.get_document_outline, user_role, filename=filename
                    ).get("page_count", 500)
                except Exception:
                    end_p = 500
            else:
                end_p = 500
        res = _call_with_role(
            vectorstore.query_by_pages,
            user_role,
            filename=filename,
            start_page=start_page,
            end_page=end_p,
            max_chunks=max_chunks,
        )
        return AccessControlGuardrail.sanitize_retrieved_evidence(res, user_role)

    @tool
    def get_section(
        filename: str,
        section_keyword: str,
        max_chunks: int = 10,
        user_role: str = "public",
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks belonging to a specific chapter, section, or topic heading.

        Args:
            filename: Target document name.
            section_keyword: Section title or number (e.g., 'Chapter 3', 'Rule 4.2').
            max_chunks: Maximum chunks to return.
            user_role: Role clearance tier of the querying user.
        """
        if AccessControlGuardrail.validate_document_clearance(filename, user_role):
            return []
        res = _call_with_role(
            vectorstore.query_by_section,
            user_role,
            filename=filename,
            section_keyword=section_keyword,
            max_chunks=max_chunks,
        )
        return AccessControlGuardrail.sanitize_retrieved_evidence(res, user_role)

    @tool
    def get_document_outline(
        filename: str,
        user_role: str = "public",
    ) -> Dict[str, Any]:
        """
        Retrieve structural outline, page count, detected sections, and multi-page milestones across the entire document.

        Args:
            filename: Target document name.
            user_role: Role clearance tier of the querying user.
        """
        if AccessControlGuardrail.validate_document_clearance(filename, user_role):
            return {"filename": filename, "total_chunks": 0, "page_count": 0, "sections": [], "outline_chunks": []}
        if hasattr(vectorstore, "get_document_outline"):
            return _call_with_role(vectorstore.get_document_outline, user_role, filename=filename)
        return {"filename": filename, "total_chunks": 0, "page_count": 0, "sections": [], "outline_chunks": []}

    return [search_documents, get_page_range, get_section, get_document_outline]

