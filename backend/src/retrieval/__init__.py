"""
src/retrieval/

Document ingestion, chunking, embedding, storage, and hybrid search.
Uses lazy attribute imports (PEP 562) so lightweight Postgres/Gemini API
deployments do not pull in chromadb or PyTorch unless ChromaVectorStore is used.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DocumentStore",
    "HybridSearchEngine",
    "load_all_documents",
    "EmbeddingPipeline",
    "ChromaVectorStore",
    "PostgresVectorStore",
]


def __getattr__(name: str) -> Any:
    if name == "DocumentStore":
        from src.retrieval.document_store import DocumentStore
        return DocumentStore
    if name == "HybridSearchEngine":
        from src.retrieval.hybrid_search import HybridSearchEngine
        return HybridSearchEngine
    if name == "load_all_documents":
        from src.retrieval.data_loader import load_all_documents
        return load_all_documents
    if name == "EmbeddingPipeline":
        from src.retrieval.embeddings import EmbeddingPipeline
        return EmbeddingPipeline
    if name == "ChromaVectorStore":
        from src.retrieval.chroma_vectorstore import ChromaVectorStore
        return ChromaVectorStore
    if name == "PostgresVectorStore":
        from src.retrieval.postgres_vectorstore import PostgresVectorStore
        return PostgresVectorStore
    raise AttributeError(f"module 'src.retrieval' has no attribute {name!r}")
