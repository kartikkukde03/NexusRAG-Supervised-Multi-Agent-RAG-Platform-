"""
backend/src/retrieval/postgres_vectorstore.py

Supabase / PostgreSQL + pgvector Hybrid Vector Store Adapter.
Implements VectorStorePort using:
  1. Dense vector similarity via pgvector (HNSW index, L2 distance)
  2. Sparse lexical search via PostgreSQL tsvector + GIN index (ts_rank_cd)
  3. Reciprocal Rank Fusion (RRF) + CrossEncoder neural reranking
  4. Neighbor-chunk expansion and RBAC pre-retrieval filtering
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from src.guardrails.nemo_guardrail import AccessControlGuardrail
from src.retrieval.embeddings import (
    EmbeddingPipeline,
    GeminiEmbeddingModel,
    normalize_content_type,
)
from src.services.postgres_db import normalize_database_url, pg_connection

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60


def _format_vector_literal(vec: List[float]) -> str:
    """Format a Python float list as a pgvector string literal e.g. '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(v):.8f}" for v in vec) + "]"


class PostgresVectorStore:
    """
    PostgreSQL + pgvector implementation of VectorStorePort.
    Compatible with Supabase (Session Pooler), Neon, RDS, and local pgvector containers.
    """

    def __init__(
        self,
        database_url: str,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        reranker_model: str = RERANKER_MODEL,
        embedding_dim: int = EMBEDDING_DIM,
        model: Optional[Any] = None,
        initialize_schema: bool = True,
        embedding_provider: str = "local",
        gemini_api_key: str = "",
        gemini_embedding_model: str = "models/gemini-embedding-001",
        enable_reranker: bool = True,
    ):
        self.database_url = normalize_database_url(database_url)
        if not self.database_url:
            raise ValueError("PostgresVectorStore requires a valid database_url.")

        self.embedding_model_name = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.reranker_model_name = reranker_model
        self.embedding_dim = embedding_dim
        self.embedding_provider = (embedding_provider or "local").strip().lower()

        if model is not None:
            self.model = model
        elif self.embedding_provider == "gemini":
            self.model = GeminiEmbeddingModel(
                api_key=gemini_api_key,
                model=gemini_embedding_model,
                output_dimensionality=embedding_dim,
            )
        else:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(embedding_model)

        self._reranker = None
        if enable_reranker and self.embedding_provider != "gemini":
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(reranker_model)
            except Exception:
                self._reranker = None

        if initialize_schema:
            self._ensure_schema()
        print(
            f"[PostgresVectorStore] Ready (pgvector | embeddings={self.embedding_provider})."
        )

    def _ensure_schema(self) -> None:
        """Create pgvector extension, document_chunks table, HNSW vector index, and GIN FTS index."""
        ddl_statements = [
            "CREATE EXTENSION IF NOT EXISTS vector;",
            f"""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER,
                section TEXT,
                content_type TEXT NOT NULL DEFAULT 'text',
                classification TEXT NOT NULL DEFAULT 'public',
                content TEXT NOT NULL,
                metadata_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding vector({self.embedding_dim}) NOT NULL,
                search_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(content, ''))) STORED,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_doc_chunks_filename ON document_chunks (filename);",
            "CREATE INDEX IF NOT EXISTS idx_doc_chunks_class ON document_chunks (classification);",
            "CREATE INDEX IF NOT EXISTS idx_doc_chunks_tsv ON document_chunks USING GIN (search_tsv);",
            (
                "CREATE INDEX IF NOT EXISTS idx_doc_chunks_hnsw "
                "ON document_chunks USING hnsw (embedding vector_l2_ops);"
            ),
        ]
        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                for stmt in ddl_statements:
                    cur.execute(stmt)

    # ── Ingestion & File Management ────────────────────────────────────────────

    def _insert_chunk_batch(
        self,
        emb_pipe: EmbeddingPipeline,
        batch_chunks: List[Any],
        filename: str,
        start_index: int,
    ) -> int:
        """Embed one small chunk batch outside Postgres, then persist in a brief transaction."""
        import gc
        from psycopg2.extras import execute_values

        batch_embeddings = emb_pipe.embed_chunks(batch_chunks)
        rows = []
        for offset, (chunk, emb) in enumerate(zip(batch_chunks, batch_embeddings)):
            idx = start_index + offset
            meta = {
                key: normalize_content_type(value) if key == "content_type" else value
                for key, value in chunk.metadata.items()
                if isinstance(value, (str, int, float, bool))
            }
            meta["filename"] = filename
            meta["chunk_index"] = idx
            chunk_id = f"{filename}::chunk-{idx}"
            rows.append(
                (
                    chunk_id,
                    filename,
                    idx,
                    meta.get("page_number"),
                    meta.get("section"),
                    normalize_content_type(meta.get("content_type", "text")),
                    str(meta.get("classification", "public")).lower(),
                    chunk.page_content,
                    json.dumps(meta, ensure_ascii=False),
                    _format_vector_literal(emb.tolist()),
                )
            )

        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO document_chunks (
                        id, filename, chunk_index, page_number, section,
                        content_type, classification, content, metadata_json, embedding
                    ) VALUES %s
                    """,
                    rows,
                    template="(%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)",
                    page_size=len(rows) or 1,
                )

        inserted = len(rows)
        del batch_embeddings, rows
        gc.collect()
        return inserted

    @staticmethod
    def _stamp_document_metadata(
        documents: List[Any],
        filename: str,
        classification: str,
    ) -> None:
        for document in documents:
            document.metadata["filename"] = filename
            document.metadata["source"] = filename
            document.metadata["classification"] = classification
            table_context = document.metadata.get("table_context")
            if table_context:
                context_lines = table_context.splitlines()
                if context_lines and context_lines[0].startswith("Document: "):
                    context_lines[0] = f"Document: {filename}"
                document.metadata["table_context"] = "\n".join(context_lines)

    def ingest_pdf_batched(
        self,
        pdf_path: str,
        filename: str,
        classification: str,
        page_batch_size: int = 8,
        embed_batch_size: int = 40,
    ) -> int:
        """
        Stream PDF extraction, chunking, embedding, and DB persistence in small
        page windows to keep peak memory well under 512MB.
        """
        import gc
        from pathlib import Path
        from src.retrieval.data_loader import iter_pdf_document_batches

        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            model=self.model,
        )

        self.delete_by_filename(filename)
        total_chunks = 0
        try:
            for doc_batch in iter_pdf_document_batches(Path(pdf_path), batch_pages=page_batch_size):
                self._stamp_document_metadata(doc_batch, filename, classification)
                chunks = emb_pipe.chunk_documents(doc_batch)
                del doc_batch
                for start in range(0, len(chunks), embed_batch_size):
                    sub_batch = chunks[start:start + embed_batch_size]
                    total_chunks += self._insert_chunk_batch(
                        emb_pipe,
                        sub_batch,
                        filename=filename,
                        start_index=total_chunks,
                    )
                del chunks
                gc.collect()
        except Exception:
            try:
                self.delete_by_filename(filename)
            except Exception:
                pass
            raise

        if total_chunks == 0:
            raise ValueError(f"Could not extract any indexable text from '{filename}'.")

        print(f"[PostgresVectorStore] Stream-stored {total_chunks} chunks for '{filename}'.")
        return total_chunks

    def build_from_documents(self, documents: List[Any], filename: str = "unknown") -> int:
        """Chunk, embed, and atomically upsert all chunks for `filename` into Postgres in low-RAM batches."""
        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            model=self.model,
        )
        chunks = emb_pipe.chunk_documents(documents)
        if not chunks:
            raise ValueError(f"No indexable text was extracted from '{filename}'.")

        total_chunks = len(chunks)
        batch_size = 40
        self.delete_by_filename(filename)
        try:
            inserted_so_far = 0
            for start in range(0, total_chunks, batch_size):
                batch_chunks = chunks[start:start + batch_size]
                inserted_so_far += self._insert_chunk_batch(
                    emb_pipe,
                    batch_chunks,
                    filename=filename,
                    start_index=inserted_so_far,
                )
        except Exception:
            try:
                self.delete_by_filename(filename)
            except Exception:
                pass
            raise

        print(f"[PostgresVectorStore] Stored {total_chunks} chunks for '{filename}'.")
        return total_chunks

    def delete_by_filename(self, filename: str) -> None:
        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM document_chunks WHERE filename = %s;", (filename,))

    def list_files(self) -> List[str]:
        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT DISTINCT filename FROM document_chunks ORDER BY filename;")
                return [row[0] for row in cur.fetchall()]

    def chunk_count(self, filename: Optional[str] = None) -> int:
        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                if filename:
                    cur.execute(
                        "SELECT COUNT(*) FROM document_chunks WHERE filename = %s;",
                        (filename,),
                    )
                else:
                    cur.execute("SELECT COUNT(*) FROM document_chunks;")
                row = cur.fetchone()
                return int(row[0]) if row else 0

    # ── Row Mapping & Reranking ────────────────────────────────────────────────

    @staticmethod
    def _row_to_chunk(
        chunk_id: str,
        filename: str,
        chunk_index: int,
        page_number: Optional[int],
        section: Optional[str],
        content_type: str,
        classification: str,
        content: str,
        metadata_json: Any,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        meta = dict(metadata_json) if isinstance(metadata_json, dict) else (
            json.loads(metadata_json) if isinstance(metadata_json, str) and metadata_json else {}
        )
        result = {
            **meta,
            "filename": filename,
            "chunk_index": chunk_index,
            "page_number": page_number,
            "section": section,
            "content_type": normalize_content_type(content_type),
            "classification": classification,
            "content": content,
            "_result_id": chunk_id,
        }
        if extra:
            result.update(extra)
        return result

    def _allowed_classifications(self, user_role: str) -> Optional[List[str]]:
        pre_filter = AccessControlGuardrail.get_pre_retrieval_filter(user_role)
        if not pre_filter:
            return None
        return pre_filter.get("classification", {}).get("$in")

    def _rerank(self, query_text: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not candidates or self._reranker is None:
            return candidates
        pairs = [[query_text, c["content"]] for c in candidates]
        scores = self._reranker.predict(pairs)
        reranked = []
        for candidate, score in zip(candidates, scores):
            reranked.append({**candidate, "rerank_score": float(score)})
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked

    def _expand_neighbors(self, reranked: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        primary = reranked[:top_k]
        seen_ids = {c.get("_result_id") for c in primary}
        supplemental: List[Dict[str, Any]] = []

        neighbor_pairs = []
        for c in primary[:3]:
            idx = c.get("chunk_index")
            fname = c.get("filename")
            if isinstance(idx, int) and fname:
                for n_idx in (idx - 1, idx + 1):
                    if n_idx >= 0:
                        neighbor_pairs.append((fname, n_idx, c.get("rerank_score", 0.0)))

        if not neighbor_pairs:
            return primary

        score_map = {(fname, n_idx): parent_score for fname, n_idx, parent_score in neighbor_pairs}
        unique_pairs = list(score_map.keys())
        where_expr = " OR ".join("(filename = %s AND chunk_index = %s)" for _ in unique_pairs)
        params = [val for fname, n_idx in unique_pairs for val in (fname, n_idx)]

        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT id, filename, chunk_index, page_number, section,
                           content_type, classification, content, metadata_json
                    FROM document_chunks
                    WHERE {where_expr};
                    """,
                    params,
                )
                for row in cur.fetchall():
                    if row[0] not in seen_ids:
                        seen_ids.add(row[0])
                        parent_score = score_map.get((row[1], row[2]), 0.0)
                        supplemental.append(
                            self._row_to_chunk(*row, extra={"rerank_score": parent_score})
                        )
        return primary + supplemental[:3]

    # ── Hybrid Retrieval ───────────────────────────────────────────────────────

    def _hybrid_query(
        self,
        query_text: str,
        top_k: int,
        filename: Optional[str] = None,
        user_role: str = "public",
    ) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []

        if filename and AccessControlGuardrail.validate_document_clearance(filename, user_role):
            return []

        candidate_k = max(top_k * 4, 30)
        allowed_classes = self._allowed_classifications(user_role)
        query_vec = _format_vector_literal(self.model.encode([query_text])[0].tolist())

        where_clauses = []
        base_params: List[Any] = []
        if filename:
            where_clauses.append("filename = %s")
            base_params.append(filename)
        if allowed_classes:
            where_clauses.append("classification = ANY(%s)")
            base_params.append(allowed_classes)

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        dense_sql = f"""
            SELECT id, filename, chunk_index, page_number, section,
                   content_type, classification, content, metadata_json,
                   (embedding <-> %s::vector) AS distance
            FROM document_chunks
            {where_sql}
            ORDER BY embedding <-> %s::vector
            LIMIT %s;
        """

        stop_words = {
            "a", "an", "the", "in", "on", "at", "to", "for", "of", "and", "or",
            "is", "are", "be", "been", "by", "as", "with", "can", "what", "which",
            "how", "under", "must", "if", "that", "this", "from", "it", "its",
            "does", "do", "shall", "may", "please", "explain", "tell", "me",
        }
        raw_terms = list(dict.fromkeys(re.findall(r"\w+", query_text, flags=re.UNICODE)))
        terms = [t for t in raw_terms if t.lower() not in stop_words] or raw_terms
        sparse_query_text = " OR ".join(terms[:12]) if terms else query_text
        fts_clauses = list(where_clauses) + ["search_tsv @@ websearch_to_tsquery('english', %s)"]
        fts_where_sql = "WHERE " + " AND ".join(fts_clauses)
        sparse_sql = f"""
            SELECT id, filename, chunk_index, page_number, section,
                   content_type, classification, content, metadata_json,
                   ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) AS bm25_score
            FROM document_chunks
            {fts_where_sql}
            ORDER BY bm25_score DESC
            LIMIT %s;
        """

        dense_candidates: List[Dict[str, Any]] = []
        sparse_candidates: List[Dict[str, Any]] = []

        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(dense_sql, [query_vec, *base_params, query_vec, candidate_k])
                for row in cur.fetchall():
                    dense_candidates.append(
                        self._row_to_chunk(*row[:9], extra={"distance": float(row[9])})
                    )

                cur.execute(
                    sparse_sql,
                    [sparse_query_text, *base_params, sparse_query_text, candidate_k],
                )
                for row in cur.fetchall():
                    sparse_candidates.append(
                        self._row_to_chunk(*row[:9], extra={"bm25_score": float(row[9])})
                    )

        dense_candidates = AccessControlGuardrail.sanitize_retrieved_evidence(dense_candidates, user_role)
        sparse_candidates = AccessControlGuardrail.sanitize_retrieved_evidence(sparse_candidates, user_role)

        if not dense_candidates and not sparse_candidates:
            return []

        fused: Dict[str, Dict[str, Any]] = {}
        for candidates in (dense_candidates, sparse_candidates):
            for rank, cand in enumerate(candidates, start=1):
                rid = cand["_result_id"]
                if rid not in fused:
                    fused[rid] = {**cand, "hybrid_score": 0.0}
                fused[rid]["hybrid_score"] += 0.5 / (RRF_K + rank)

        fusion_ranked = sorted(fused.values(), key=lambda x: x["hybrid_score"], reverse=True)
        top_candidates = fusion_ranked[:max(top_k + 4, 10)]
        reranked = self._rerank(query_text, top_candidates)
        return self._expand_neighbors(reranked, top_k)

    # ── Public VectorStorePort Interface ───────────────────────────────────────

    def query(
        self, query_text: str, filename: str, top_k: int = 5, user_role: str = "public"
    ) -> List[Dict[str, Any]]:
        return self._hybrid_query(query_text, top_k, filename=filename, user_role=user_role)

    def query_all(
        self, query_text: str, top_k: int = 5, user_role: str = "public"
    ) -> List[Dict[str, Any]]:
        return self._hybrid_query(query_text, top_k, user_role=user_role)

    def query_by_pages(
        self,
        filename: str,
        start_page: int,
        end_page: int,
        max_chunks: int = 15,
        user_role: str = "public",
    ) -> List[Dict[str, Any]]:
        if AccessControlGuardrail.validate_document_clearance(filename, user_role):
            return []
        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, filename, chunk_index, page_number, section,
                           content_type, classification, content, metadata_json
                    FROM document_chunks
                    WHERE filename = %s AND page_number BETWEEN %s AND %s
                    ORDER BY page_number ASC, chunk_index ASC
                    LIMIT %s;
                    """,
                    (filename, start_page, end_page, max_chunks),
                )
                rows = [self._row_to_chunk(*row) for row in cur.fetchall()]
        return AccessControlGuardrail.sanitize_retrieved_evidence(rows, user_role)

    def query_by_section(
        self,
        filename: str,
        section_keyword: str,
        max_chunks: int = 15,
        user_role: str = "public",
    ) -> List[Dict[str, Any]]:
        if AccessControlGuardrail.validate_document_clearance(filename, user_role):
            return []
        like_pat = f"%{section_keyword}%"
        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, filename, chunk_index, page_number, section,
                           content_type, classification, content, metadata_json
                    FROM document_chunks
                    WHERE filename = %s
                      AND (COALESCE(section, '') ILIKE %s OR LEFT(content, 150) ILIKE %s)
                    ORDER BY page_number ASC, chunk_index ASC
                    LIMIT %s;
                    """,
                    (filename, like_pat, like_pat, max_chunks),
                )
                rows = [self._row_to_chunk(*row) for row in cur.fetchall()]
        return AccessControlGuardrail.sanitize_retrieved_evidence(rows, user_role)

    def get_all_document_chunks(
        self, filename: str, user_role: str = "public"
    ) -> List[Dict[str, Any]]:
        if AccessControlGuardrail.validate_document_clearance(filename, user_role):
            return []
        with pg_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, filename, chunk_index, page_number, section,
                           content_type, classification, content, metadata_json
                    FROM document_chunks
                    WHERE filename = %s
                    ORDER BY page_number ASC, chunk_index ASC;
                    """,
                    (filename,),
                )
                rows = [self._row_to_chunk(*row) for row in cur.fetchall()]
        return AccessControlGuardrail.sanitize_retrieved_evidence(rows, user_role)

    def get_document_outline(self, filename: str, user_role: str = "public") -> dict:
        all_items = self.get_all_document_chunks(filename, user_role=user_role)
        total_chunks = len(all_items)
        if total_chunks == 0:
            return {"filename": filename, "total_chunks": 0, "page_count": 0, "sections": [], "outline_chunks": []}

        sections_seen: List[str] = []
        page_numbers: List[int] = []
        for item in all_items:
            page_numbers.append(item.get("page_number") or 1)
            sec = item.get("section")
            if sec and sec not in sections_seen:
                sections_seen.append(sec)
        page_count = max(page_numbers) if page_numbers else 1
        return {
            "filename": filename,
            "total_chunks": total_chunks,
            "page_count": page_count,
            "sections": sections_seen,
            "outline_chunks": all_items[:20],
        }

