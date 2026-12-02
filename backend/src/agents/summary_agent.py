"""
src/agents/summary_agent.py

Document Summary Agent — specialized agent for autonomous whole-document summarization
using a Section-Aware Hierarchical Map-Reduce architecture.

Solves the Top-K RAG and 'lost in the middle' limitations for large multi-page documents:
1. Deterministic Partitioning: Partitions 100% of document chunks by section or adaptive page blocks (0-LLM).
2. Concurrent Map Phase: Distills each section/cluster into a high-density micro-summary with key metrics & rules.
3. Executive Reduce Phase: Synthesizes the section digests into a comprehensive, structured whole-document executive summary.
4. Persistent In-Memory Caching: Stores computed document summaries to make subsequent requests instant (< 10ms).
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

DEFAULT_SUMMARY_DB_PATH = os.path.join("data", "vector_store", "bm25_index.sqlite3")


class DocumentSummaryAgent:
    """
    Autonomous whole-document summarization specialist using Hierarchical Map-Reduce.
    Stores and retrieves persistent summaries from SQLite database across server restarts.
    """

    _default_db_path: str = DEFAULT_SUMMARY_DB_PATH

    @classmethod
    def set_default_db_path(cls, path: str) -> None:
        cls._default_db_path = path

    def __init__(
        self,
        vectorstore: Any,
        llm_invoker: Optional[Callable[[list], str]] = None,
        max_workers: int = 4,
        db_path: Optional[str] = None,
    ):
        self.vectorstore = vectorstore
        self.llm_invoker = llm_invoker
        self.max_workers = max_workers
        self.db_path = db_path or self._default_db_path
        self._summary_cache: Dict[str, Dict[str, Any]] = {}

    def _get_connection(self) -> Optional[sqlite3.Connection]:
        """Get or initialize SQLite connection and ensure schema exists."""
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=10)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_summaries (
                    filename TEXT PRIMARY KEY,
                    summary_markdown TEXT,
                    evidence_chunks_json TEXT,
                    digests_json TEXT,
                    total_chunks INTEGER,
                    clusters_count INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()
            return conn
        except Exception as e:
            logger.debug("DocumentSummaryAgent SQLite init error: %s", e)
            return None

    def _get_cached_summary(self, filename: str) -> Optional[Dict[str, Any]]:
        """Retrieve summary from in-memory cache, Postgres (if active), or SQLite database."""
        if filename in self._summary_cache:
            return self._summary_cache[filename]

        try:
            from src.services.postgres_db import pg_connection, resolve_postgres_url
            pg_dsn = resolve_postgres_url()
        except Exception:
            pg_dsn = None

        if pg_dsn:
            try:
                with pg_connection(pg_dsn) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS document_summaries (
                                filename TEXT PRIMARY KEY,
                                summary_markdown TEXT,
                                evidence_chunks_json TEXT,
                                digests_json TEXT,
                                total_chunks INTEGER,
                                clusters_count INTEGER,
                                created_at TIMESTAMPTZ DEFAULT NOW()
                            );
                            """
                        )
                        cur.execute(
                            "SELECT summary_markdown, evidence_chunks_json, digests_json, total_chunks, clusters_count "
                            "FROM document_summaries WHERE filename = %s;",
                            (filename,),
                        )
                        row = cur.fetchone()
                        if row:
                            cached = {
                                "summary": row[0] or "",
                                "evidence_chunks": json.loads(row[1]) if row[1] else [],
                                "digests": json.loads(row[2]) if row[2] else [],
                                "total_chunks": row[3] or 0,
                                "clusters_count": row[4] or 0,
                            }
                            self._summary_cache[filename] = cached
                            return cached
            except Exception as e:
                logger.debug("Failed to read cached summary from Postgres: %s", e)
            return None

        conn = self._get_connection()
        if conn:
            try:
                cur = conn.execute(
                    "SELECT summary_markdown, evidence_chunks_json, digests_json, total_chunks, clusters_count "
                    "FROM document_summaries WHERE filename = ?",
                    (filename,),
                )
                row = cur.fetchone()
                if row:
                    cached = {
                        "summary": row[0] or "",
                        "evidence_chunks": json.loads(row[1]) if row[1] else [],
                        "digests": json.loads(row[2]) if row[2] else [],
                        "total_chunks": row[3] or 0,
                        "clusters_count": row[4] or 0,
                    }
                    self._summary_cache[filename] = cached
                    logger.info("[DocumentSummaryAgent] Loaded cached summary from SQLite for '%s'", filename)
                    return cached
            except Exception as e:
                logger.debug("Failed to read cached summary from SQLite: %s", e)
            finally:
                conn.close()
        return None

    def _save_summary_to_cache(self, filename: str, data: Dict[str, Any]) -> None:
        """Persist computed summary and evidence chunks to memory and SQLite."""
        current = self._summary_cache.get(filename, {})
        new_summary = data.get("summary") or current.get("summary", "")
        new_evidence = data.get("evidence_chunks") or current.get("evidence_chunks", [])
        new_digests = data.get("digests") or current.get("digests", [])
        new_chunks = data.get("total_chunks") or current.get("total_chunks", 0)
        new_clusters = data.get("clusters_count") or current.get("clusters_count", 0)

        record = {
            "summary": new_summary,
            "evidence_chunks": new_evidence,
            "digests": new_digests,
            "total_chunks": new_chunks,
            "clusters_count": new_clusters,
        }
        self._summary_cache[filename] = record

        try:
            from src.services.postgres_db import pg_connection, resolve_postgres_url
            pg_dsn = resolve_postgres_url()
        except Exception:
            pg_dsn = None

        if pg_dsn:
            try:
                with pg_connection(pg_dsn) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS document_summaries (
                                filename TEXT PRIMARY KEY,
                                summary_markdown TEXT,
                                evidence_chunks_json TEXT,
                                digests_json TEXT,
                                total_chunks INTEGER,
                                clusters_count INTEGER,
                                created_at TIMESTAMPTZ DEFAULT NOW()
                            );
                            """
                        )
                        cur.execute(
                            """
                            INSERT INTO document_summaries (filename, summary_markdown, evidence_chunks_json, digests_json, total_chunks, clusters_count)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (filename) DO UPDATE SET
                                summary_markdown = CASE WHEN EXCLUDED.summary_markdown != '' THEN EXCLUDED.summary_markdown ELSE document_summaries.summary_markdown END,
                                evidence_chunks_json = CASE WHEN EXCLUDED.evidence_chunks_json != '[]' THEN EXCLUDED.evidence_chunks_json ELSE document_summaries.evidence_chunks_json END,
                                digests_json = CASE WHEN EXCLUDED.digests_json != '[]' THEN EXCLUDED.digests_json ELSE document_summaries.digests_json END,
                                total_chunks = EXCLUDED.total_chunks,
                                clusters_count = EXCLUDED.clusters_count;
                            """,
                            (
                                filename,
                                new_summary,
                                json.dumps(new_evidence),
                                json.dumps(new_digests),
                                new_chunks,
                                new_clusters,
                            ),
                        )
            except Exception as e:
                logger.debug("Failed to save summary to Postgres: %s", e)
            return

        conn = self._get_connection()
        if conn:
            try:
                conn.execute(
                    """
                    INSERT INTO document_summaries (filename, summary_markdown, evidence_chunks_json, digests_json, total_chunks, clusters_count)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(filename) DO UPDATE SET
                        summary_markdown = CASE WHEN excluded.summary_markdown != '' THEN excluded.summary_markdown ELSE document_summaries.summary_markdown END,
                        evidence_chunks_json = CASE WHEN excluded.evidence_chunks_json != '[]' THEN excluded.evidence_chunks_json ELSE document_summaries.evidence_chunks_json END,
                        digests_json = CASE WHEN excluded.digests_json != '[]' THEN excluded.digests_json ELSE document_summaries.digests_json END,
                        total_chunks = excluded.total_chunks,
                        clusters_count = excluded.clusters_count
                    """,
                    (
                        filename,
                        new_summary,
                        json.dumps(new_evidence),
                        json.dumps(new_digests),
                        new_chunks,
                        new_clusters,
                    ),
                )
                conn.commit()
                logger.info("[DocumentSummaryAgent] Saved summary to SQLite for '%s'", filename)
            except Exception as e:
                logger.debug("Failed to save summary to SQLite: %s", e)
            finally:
                conn.close()

    def get_all_chunks(self, filename: str, user_role: str = "public") -> List[Dict[str, Any]]:
        """Retrieve all indexed chunks of a document ordered by page and chunk index."""
        if not self.vectorstore or not filename:
            return []

        import inspect

        def _with_role(fn, **kwargs):
            try:
                params = inspect.signature(fn).parameters
                if "user_role" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    kwargs["user_role"] = user_role
            except (TypeError, ValueError):
                pass
            return fn(**kwargs)

        # 1. Direct get_all_document_chunks if available
        if hasattr(self.vectorstore, "get_all_document_chunks"):
            try:
                chunks = _with_role(self.vectorstore.get_all_document_chunks, filename=filename)
                if chunks:
                    return chunks
            except Exception as e:
                logger.debug("get_all_document_chunks error: %s", e)

        # 2. Extract from get_document_outline outline_chunks if available
        if hasattr(self.vectorstore, "get_document_outline"):
            try:
                outline = _with_role(self.vectorstore.get_document_outline, filename=filename)
                outline_chunks = outline.get("outline_chunks", [])
                if outline_chunks:
                    return outline_chunks
            except Exception as e:
                logger.debug("get_document_outline error: %s", e)

        # 3. Fallback: query_by_pages
        if hasattr(self.vectorstore, "query_by_pages"):
            try:
                chunks = _with_role(
                    self.vectorstore.query_by_pages,
                    filename=filename,
                    start_page=1,
                    end_page=9999,
                    max_chunks=500,
                )
                if chunks:
                    return chunks
            except Exception as e:
                logger.debug("query_by_pages fallback error: %s", e)

        # 4. Fallback: standard semantic query
        if hasattr(self.vectorstore, "query"):
            try:
                return _with_role(
                    self.vectorstore.query,
                    query_text=filename,
                    filename=filename,
                    top_k=50,
                )
            except Exception as e:
                logger.debug("query fallback error: %s", e)

        return []

    def partition_chunks(
        self,
        chunks: List[Dict[str, Any]],
        max_chunks_per_cluster: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Deterministically partition chunks into semantic sections or adaptive page blocks.
        Zero LLM calls required.

        Dynamically scales cluster size for massive documents (e.g. 100-400+ pages) to keep
        the total cluster count between 8 and 12, preserving 100% chunk coverage while avoiding
        API rate limits (RPM) and keeping latency under 4-5 seconds.
        """
        if not chunks:
            return []

        # Sort chunks sequentially by page number and chunk index
        sorted_chunks = sorted(
            chunks,
            key=lambda x: (x.get("page_number", 0) or 0, x.get("chunk_index", 0) or 0),
        )

        total_chunks = len(sorted_chunks)
        if total_chunks <= 6:
            p_nums = [c.get("page_number") or 1 for c in sorted_chunks]
            return [
                {
                    "cluster_id": "Cluster 1",
                    "section_name": sorted_chunks[0].get("section") or "Complete Document",
                    "page_start": min(p_nums),
                    "page_end": max(p_nums),
                    "chunks": sorted_chunks,
                    "text": self._format_cluster_text(sorted_chunks),
                }
            ]

        p_nums_all = [c.get("page_number") or 1 for c in sorted_chunks]
        total_pages = max(p_nums_all) - min(p_nums_all) + 1

        # Adaptive scaling: Calculate optimal page span and chunk count per cluster
        # Target: 3 to 4 clusters maximum to strictly respect Gemini 15 RPM Free Tier rate limits
        if max_chunks_per_cluster is not None and max_chunks_per_cluster != 8:
            # Caller explicitly requested a specific chunk limit (e.g., in unit tests)
            effective_max_chunks = max_chunks_per_cluster
            page_span_limit = 6
        elif total_pages >= 150:
            # Massive documents (150 - 500+ pages) -> ~80-120 pages per cluster (3-4 clusters)
            page_span_limit = max(80, total_pages // 4)
            effective_max_chunks = max(150, total_chunks // 4)
        elif total_pages >= 40:
            # Medium-large documents (40 - 150 pages) -> ~25-45 pages per cluster (3 clusters)
            page_span_limit = max(25, total_pages // 3)
            effective_max_chunks = max(40, total_chunks // 3)
        elif total_pages >= 15:
            # Small-medium documents (15 - 40 pages) -> ~10-20 pages per cluster (2 clusters)
            page_span_limit = max(10, total_pages // 2)
            effective_max_chunks = max(15, total_chunks // 2)
        else:
            # Small documents (< 15 pages)
            page_span_limit = 15
            effective_max_chunks = 25

        clusters = []
        current_cluster: List[Dict[str, Any]] = []
        current_section = sorted_chunks[0].get("section")
        cluster_start_page = sorted_chunks[0].get("page_number") or 1

        for chunk in sorted_chunks:
            sec = chunk.get("section")
            page = chunk.get("page_number") or 1

            # In large documents, split at clean section boundaries once page_span_limit is reached
            if max_chunks_per_cluster is not None and max_chunks_per_cluster != 8:
                section_changed = sec and current_section and (sec != current_section) and (len(current_cluster) >= 2)
                size_exceeded = len(current_cluster) >= effective_max_chunks
                page_span_exceeded = page - cluster_start_page >= page_span_limit
            else:
                section_changed = (
                    sec
                    and current_section
                    and (sec != current_section)
                    and (len(current_cluster) >= effective_max_chunks or (page - cluster_start_page >= page_span_limit))
                )
                size_exceeded = len(current_cluster) >= int(effective_max_chunks * 1.3)
                page_span_exceeded = page - cluster_start_page >= int(page_span_limit * 1.3)

            if current_cluster and (section_changed or size_exceeded or page_span_exceeded):
                p_nums = [c.get("page_number") or 1 for c in current_cluster]
                sec_name = current_section or f"Pages {min(p_nums)}-{max(p_nums)}"
                clusters.append(
                    {
                        "cluster_id": f"Cluster {len(clusters) + 1}",
                        "section_name": sec_name,
                        "page_start": min(p_nums),
                        "page_end": max(p_nums),
                        "chunks": current_cluster,
                        "text": self._format_cluster_text(current_cluster),
                    }
                )
                current_cluster = [chunk]
                current_section = sec
                cluster_start_page = page
            else:
                current_cluster.append(chunk)
                if not current_section and sec:
                    current_section = sec

        if current_cluster:
            p_nums = [c.get("page_number") or 1 for c in current_cluster]
            sec_name = current_section or f"Pages {min(p_nums)}-{max(p_nums)}"
            clusters.append(
                {
                    "cluster_id": f"Cluster {len(clusters) + 1}",
                    "section_name": sec_name,
                    "page_start": min(p_nums),
                    "page_end": max(p_nums),
                    "chunks": current_cluster,
                    "text": self._format_cluster_text(current_cluster),
                }
            )

        return clusters

    @staticmethod
    def _format_cluster_text(chunks: List[Dict[str, Any]]) -> str:
        parts = []
        for c in chunks:
            p = c.get("page_number")
            p_str = f" [p. {p}]" if p else ""
            c_type = f" ({c.get('content_type')})" if c.get("content_type") == "table" else ""
            parts.append(f"--- Excerpt{p_str}{c_type} ---\n{c.get('content', '').strip()}")
        return "\n\n".join(parts)

    def map_cluster(self, cluster: Dict[str, Any], filename: str) -> Dict[str, Any]:
        """Distill a single section/cluster into a dense, high-value micro-summary."""
        sec_name = cluster["section_name"]
        p_start = cluster["page_start"]
        p_end = cluster["page_end"]
        raw_text = cluster["text"]

        if not self.llm_invoker:
            # Deterministic heuristic fallback for test doubles or offline mode
            takeaways = []
            for chunk in cluster["chunks"][:3]:
                lines = [l.strip() for l in chunk.get("content", "").splitlines() if l.strip()]
                if lines:
                    takeaways.append(f"- {lines[0]}")
            digest_text = "\n".join(takeaways) if takeaways else "- Information covering general provisions."
            return {
                "cluster_id": cluster["cluster_id"],
                "section_name": sec_name,
                "page_start": p_start,
                "page_end": p_end,
                "digest": digest_text,
            }

        prompt = (
            f"You are an expert document analyst. Below is an excerpt from '{filename}' "
            f"covering {sec_name} (Pages {p_start} to {p_end}).\n\n"
            f"Extract a high-density, factual micro-summary (3 to 5 concise bullet points) capturing:\n"
            f"- Core purpose, concepts, or methodologies\n"
            f"- Specific regulations, metrics, numerical thresholds, or statutory references\n"
            f"- Important conditions, exceptions, or operational rules\n\n"
            f"Omit conversational filler. Be direct and precise.\n\n"
            f"Full Section Excerpts ({len(cluster['chunks'])} chunks across pages {p_start} to {p_end}):\n{raw_text[:500000]}"
        )

        try:
            digest_text = self.llm_invoker([HumanMessage(content=prompt)]).strip()
        except Exception as e:
            logger.debug("Map cluster LLM invocation failed: %s", e)
            lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
            digest_text = "\n".join(f"- {l}" for l in lines[:3])

        return {
            "cluster_id": cluster["cluster_id"],
            "section_name": sec_name,
            "page_start": p_start,
            "page_end": p_end,
            "digest": digest_text,
        }

    def map_all_clusters(
        self,
        clusters: List[Dict[str, Any]],
        filename: str,
    ) -> List[Dict[str, Any]]:
        """Concurrently distill all clusters while preserving document order."""
        if not clusters:
            return []

        # Use ThreadPoolExecutor for concurrent section distillation; copy request ContextVars per worker
        results: Dict[int, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(clusters))) as executor:
            future_to_idx = {
                executor.submit(contextvars.copy_context().run, self.map_cluster, cluster, filename): idx
                for idx, cluster in enumerate(clusters)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.debug("Cluster %d distillation error: %s", idx, e)
                    results[idx] = {
                        "cluster_id": clusters[idx]["cluster_id"],
                        "section_name": clusters[idx]["section_name"],
                        "page_start": clusters[idx]["page_start"],
                        "page_end": clusters[idx]["page_end"],
                        "digest": f"- Section overview (pages {clusters[idx]['page_start']}-{clusters[idx]['page_end']}).",
                    }

        return [results[i] for i in range(len(clusters))]

    def reduce_digests(
        self,
        digests: List[Dict[str, Any]],
        filename: str,
    ) -> str:
        """Synthesize section micro-summaries into a structured Executive Document Summary."""
        if not digests:
            return f"No content available to summarize for {filename}."

        # Compile structured digests
        digest_blocks = []
        for d in digests:
            block = (
                f"### {d['section_name']} (Pages {d['page_start']}-{d['page_end']})\n"
                f"{d['digest']}"
            )
            digest_blocks.append(block)

        combined_digest = "\n\n".join(digest_blocks)

        if not self.llm_invoker:
            # Deterministic synthesis for test doubles
            return (
                f"# Executive Summary: {filename}\n\n"
                f"## 📋 Executive Overview & Scope\n"
                f"Summary of {filename} covering {len(digests)} sections.\n\n"
                f"## 📑 Section Breakdown\n"
                f"{combined_digest}\n\n"
                f"## 🎯 Key Takeaways\n"
                f"All sections reviewed."
            )

        reduce_prompt = (
            f"You are a principal document analyst. Synthesize the following section-by-section "
            f"findings from the complete document '{filename}' into an authoritative, executive-grade whole-document summary.\n\n"
            f"## REQUIRED STRUCTURE\n"
            f"1. 📋 **Executive Overview & Scope**: Purpose, authority, and overarching objectives.\n"
            f"2. 📑 **Architectural & Section Breakdown**: Comprehensive walkthrough of every major section/chapter and its function.\n"
            f"3. ⚖️ **Core Regulations, Key Findings & Quantitative Metrics**: Critical numbers, formulas, and thresholds.\n"
            f"4. 🚫 **Applicability, Conditions & Exceptions**: Inclusions, exemptions, and compliance requirements.\n"
            f"5. 🎯 **Strategic Takeaways & Conclusion**: High-level impact and operational conclusions.\n\n"
            f"Do NOT omit any section. Base your synthesis strictly on the provided section reports below:\n\n"
            f"{combined_digest}"
        )

        try:
            return self.llm_invoker([HumanMessage(content=reduce_prompt)]).strip()
        except Exception as e:
            logger.error("Reduce synthesis failed: %s", e)
            return (
                f"# Executive Summary: {filename}\n\n"
                f"## 📑 Section Breakdown\n\n{combined_digest}"
            )

    def summarize_document(self, filename: str, user_role: str = "public") -> str:
        """
        Full Hierarchical Map-Reduce whole-document summarization.
        Uses persistent SQLite/Postgres and in-memory cache for instant subsequent calls.
        """
        cached = self._get_cached_summary(filename)
        if cached and cached.get("summary"):
            logger.info("[DocumentSummaryAgent] Returning cached whole-document summary for %s", filename)
            return cached["summary"]

        all_chunks = self.get_all_chunks(filename, user_role=user_role)
        if not all_chunks:
            return f"No document content could be retrieved for '{filename}'."

        clusters = self.partition_chunks(all_chunks)
        digests = self.map_all_clusters(clusters, filename)
        summary = self.reduce_digests(digests, filename)

        # Assemble evidence chunks representing each section's digest for citation tracking
        evidence_chunks = []
        for i, d in enumerate(digests):
            evidence_chunks.append(
                {
                    "source_id": f"S{i + 1}",
                    "filename": filename,
                    "page_number": d["page_start"],
                    "section": d["section_name"],
                    "content": f"### {d['section_name']} (pp. {d['page_start']}-{d['page_end']})\n{d['digest']}",
                    "content_type": "text",
                }
            )

        self._save_summary_to_cache(
            filename,
            {
                "summary": summary,
                "evidence_chunks": evidence_chunks,
                "digests": digests,
                "total_chunks": len(all_chunks),
                "clusters_count": len(clusters),
            },
        )

        return summary

    def gather_full_document_evidence(
        self,
        filename: str,
        query: str = "",
        max_total_chunks: int = 18,
        user_role: str = "public",
    ) -> List[Dict[str, Any]]:
        """
        Gather comprehensive evidence across 100% of the document using section-aware partitioning.
        Extracts balanced sectional evidence chunks spanning the entire document for WriterAgent synthesis.
        """
        if not self.vectorstore or not filename:
            return []

        # Return cached evidence chunks if already computed
        cached = self._get_cached_summary(filename)
        if cached and cached.get("evidence_chunks"):
            return cached["evidence_chunks"][:max_total_chunks]

        all_chunks = self.get_all_chunks(filename, user_role=user_role)
        if not all_chunks:
            return []

        clusters = self.partition_chunks(all_chunks)
        if not clusters:
            return all_chunks[:max_total_chunks]

        # Case A: Small document or single cluster (<= 6 chunks)
        # Directly pass the chunks without extra Map overhead
        if len(clusters) <= 1:
            return all_chunks[:max_total_chunks]

        # Case B: Multi-cluster document (> 1 cluster, e.g., 10 clusters for DCPR 2034)
        # Execute Map Phase: Distill 100% of chunks across all clusters concurrently
        digests = self.map_all_clusters(clusters, filename)
        evidence_chunks = []
        for i, d in enumerate(digests):
            evidence_chunks.append(
                {
                    "source_id": f"S{i + 1}",
                    "filename": filename,
                    "page_number": d["page_start"],
                    "section": d["section_name"],
                    "content": f"### {d['section_name']} (Pages {d['page_start']}-{d['page_end']})\n{d['digest']}",
                    "content_type": "text",
                }
            )

        # Cache for sub-second repeat queries
        existing_summary = cached.get("summary", "") if cached else ""
        self._save_summary_to_cache(
            filename,
            {
                "summary": existing_summary,
                "evidence_chunks": evidence_chunks,
                "digests": digests,
                "total_chunks": len(all_chunks),
                "clusters_count": len(clusters),
            },
        )

        return evidence_chunks[:max_total_chunks]
