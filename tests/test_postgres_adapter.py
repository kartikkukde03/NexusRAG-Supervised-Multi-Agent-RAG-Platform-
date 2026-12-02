import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from langchain_core.documents import Document

from src.config import Settings
from src.core.ports import VectorStorePort
from src.retrieval.postgres_vectorstore import PostgresVectorStore, _format_vector_literal


class _FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        return np.array([[0.1] * 384 for _ in texts], dtype=np.float32)


class _FakeCursor:
    def __init__(self, fetchall_queue=None, fetchone_queue=None):
        self.executed = []
        self.fetchall_queue = list(fetchall_queue or [])
        self.fetchone_queue = list(fetchone_queue or [])

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        if self.fetchall_queue:
            return self.fetchall_queue.pop(0)
        return []

    def fetchone(self):
        if self.fetchone_queue:
            return self.fetchone_queue.pop(0)
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.committed = False
        self.closed = False

    def cursor(self):
        return self._cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        pass

    def close(self):
        self.closed = True


class TestPostgresAdapter(unittest.TestCase):
    def test_supabase_settings_auto_sslmode_and_detection(self):
        s_chroma = Settings(storage_backend="chroma", database_url="")
        self.assertFalse(s_chroma.is_postgres_backend())

        s_supa = Settings(
            storage_backend="supabase",
            database_url="postgresql://postgres.abc:pw@aws-0-ap-south-1.pooler.supabase.com:5432/postgres",
        )
        self.assertTrue(s_supa.is_postgres_backend())
        resolved = s_supa.resolved_database_url()
        self.assertIn("sslmode=require", resolved)

        # Unescaped '@' and '#' inside password should be safely percent-encoded
        s_special = Settings(
            storage_backend="supabase",
            database_url="postgresql://postgres.abc:my@pass#09@aws-1-ap-northeast-1.pooler.supabase.com:5432/postgres",
        )
        encoded = s_special.resolved_database_url()
        self.assertIn(":my%40pass%2309@aws-1-ap-northeast-1.pooler.supabase.com:5432", encoded)

    def test_vector_literal_formatting(self):
        lit = _format_vector_literal([0.5, -0.25])
        self.assertEqual(lit, "[0.50000000,-0.25000000]")

    def test_postgres_vectorstore_satisfies_port_and_runs_hybrid_query(self):
        dense_rows = [
            (
                "bylaws.pdf::chunk-0",
                "bylaws.pdf",
                0,
                4,
                "Section 2",
                "text",
                "public",
                "Minimum setback is 3 meters.",
                {"filename": "bylaws.pdf", "page_number": 4},
                0.12,
            )
        ]
        sparse_rows = [
            (
                "bylaws.pdf::chunk-0",
                "bylaws.pdf",
                0,
                4,
                "Section 2",
                "text",
                "public",
                "Minimum setback is 3 meters.",
                {"filename": "bylaws.pdf", "page_number": 4},
                0.85,
            )
        ]
        fake_cur = _FakeCursor(fetchall_queue=[dense_rows, sparse_rows])
        fake_conn = _FakeConnection(fake_cur)

        with patch("psycopg2.connect", return_value=fake_conn):
            store = PostgresVectorStore(
                database_url="postgresql://postgres.ref:pw@aws-0-us-east-1.pooler.supabase.com:5432/postgres",
                model=_FakeEmbeddingModel(),
                initialize_schema=True,
            )
            store._reranker = None  # Avoid network download in unit test
            self.assertIsInstance(store, VectorStorePort)

            # Verify schema DDL executed
            ddl_joined = "\n".join(sql for sql, _ in fake_cur.executed)
            self.assertIn("CREATE EXTENSION IF NOT EXISTS vector", ddl_joined)
            self.assertIn("CREATE TABLE IF NOT EXISTS document_chunks", ddl_joined)

            # Execute hybrid query
            results = store.query("setback meters", filename="bylaws.pdf", top_k=5, user_role="public")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["filename"], "bylaws.pdf")
            self.assertEqual(results[0]["page_number"], 4)
            self.assertIn("3 meters", results[0]["content"])
            self.assertGreater(results[0]["hybrid_score"], 0.0)

    def test_postgres_ingestion_batches_and_replaces_file(self):
        fake_cur = _FakeCursor()
        fake_conn = _FakeConnection(fake_cur)

        docs = [
            Document(page_content="Clause 1: Building height limit is 15m.", metadata={"page_number": 1, "content_type": "text"}),
            Document(page_content="Clause 2: Fire exit width is 1.5m.", metadata={"page_number": 2, "content_type": "text"}),
        ]

        with patch("psycopg2.connect", return_value=fake_conn), patch(
            "psycopg2.extras.execute_values"
        ) as mock_exec_values:
            store = PostgresVectorStore(
                database_url="postgresql://postgres.ref:pw@aws-0-us-east-1.pooler.supabase.com:5432/postgres",
                model=_FakeEmbeddingModel(),
                initialize_schema=False,
            )
            store._reranker = None
            count = store.build_from_documents(docs, filename="code.pdf")

            self.assertEqual(count, 2)
            self.assertTrue(any("DELETE FROM document_chunks" in sql for sql, _ in fake_cur.executed))
            mock_exec_values.assert_called_once()
            inserted_rows = mock_exec_values.call_args[0][2]
            self.assertEqual(len(inserted_rows), 2)
            self.assertEqual(inserted_rows[0][1], "code.pdf")

    def test_lite_mode_gemini_embeddings_works_without_torch_or_chromadb(self):
        import sys
        from src.retrieval.embeddings import GeminiEmbeddingModel

        fake_client = MagicMock()
        fake_client.embed_documents.return_value = [[0.2] * 384]

        with patch.dict(
            sys.modules,
            {
                "sentence_transformers": None,
                "chromadb": None,
                "nest_asyncio": None,
                "nemoguardrails": None,
            },
        ), patch(
            "langchain_google_genai.GoogleGenerativeAIEmbeddings", return_value=fake_client
        ):
            import importlib
            import src.guardrails.nemo_guardrail as ng_mod
            importlib.reload(ng_mod)
            from api.app import create_app

            self.assertIsNotNone(create_app)
            gem = GeminiEmbeddingModel(api_key="test-key", output_dimensionality=384)
            arr = gem.encode(["hello world"])
            self.assertEqual(arr.shape, (1, 384))

            fake_cur = _FakeCursor(fetchall_queue=[[], []])
            fake_conn = _FakeConnection(fake_cur)
            with patch("psycopg2.connect", return_value=fake_conn):
                store = PostgresVectorStore(
                    database_url="postgresql://postgres.ref:pw@aws-0-us-east-1.pooler.supabase.com:5432/postgres",
                    embedding_provider="gemini",
                    gemini_api_key="test-key",
                    enable_reranker=False,
                    initialize_schema=False,
                )
                self.assertIsNone(store._reranker)
                self.assertEqual(store.query("test", filename="doc.pdf", top_k=3), [])

    def test_postgres_streaming_pdf_batched_ingestion(self):
        import tempfile
        from pathlib import Path
        import pymupdf

        fake_cur = _FakeCursor()
        fake_conn = _FakeConnection(fake_cur)
        inserted_batches = []

        def _capture_execute_values(cur, sql, rows, **kwargs):
            inserted_batches.append(list(rows))

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "multi_page.pdf"
            pdf = pymupdf.open()
            for page_num in range(1, 18):
                page = pdf.new_page()
                page.insert_text(
                    (50, 50),
                    f"Section {page_num}: Zoning rule and setback specification for sector {page_num}. " * 3,
                )
            pdf.save(pdf_path)
            pdf.close()

            with patch("psycopg2.connect", return_value=fake_conn), patch(
                "psycopg2.extras.execute_values", side_effect=_capture_execute_values
            ):
                store = PostgresVectorStore(
                    database_url="postgresql://postgres.ref:pw@aws-0-us-east-1.pooler.supabase.com:5432/postgres",
                    model=_FakeEmbeddingModel(),
                    enable_reranker=False,
                    initialize_schema=False,
                )
                total = store.ingest_pdf_batched(
                    str(pdf_path),
                    filename="multi_page.pdf",
                    classification="internal",
                    page_batch_size=5,
                    embed_batch_size=4,
                )

        all_rows = [row for batch in inserted_batches for row in batch]
        self.assertEqual(total, len(all_rows))
        self.assertGreaterEqual(total, 17)
        self.assertGreater(len(inserted_batches), 1)
        self.assertEqual([r[2] for r in all_rows], list(range(total)))
        self.assertTrue(all(r[1] == "multi_page.pdf" for r in all_rows))
        self.assertTrue(all(r[6] == "internal" for r in all_rows))
        self.assertTrue(any("DELETE FROM document_chunks" in sql for sql, _ in fake_cur.executed))


if __name__ == "__main__":
    unittest.main()

