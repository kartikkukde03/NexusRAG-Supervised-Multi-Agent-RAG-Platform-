import json
import threading
import time
import unittest
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.app import create_app
from src.agents.contracts import AgentQueryResult
from src.chat_service import ChatService
from src.config import Settings
from src.core.ports import GuardrailPort, RBACRegistryPort, VectorStorePort
from src.guardrails.nemo_guardrail import NeMoGuardrailService
from src.orchestration.graph import MultiAgentRAGGraph
from src.services.cost_service import CostService


class _ThreadAwareFakeLLM:
    def invoke(self, messages):
        prompt_text = " ".join(str(getattr(m, "content", "")) for m in messages)
        if "doc_A.pdf" in prompt_text:
            time.sleep(0.05)
            return SimpleNamespace(
                content="Answer strictly from A [S1].",
                usage_metadata={"input_tokens": 1000, "output_tokens": 100},
            )
        return SimpleNamespace(
            content="Answer strictly from B [S1].",
            usage_metadata={"input_tokens": 2500, "output_tokens": 250},
        )

    def stream(self, messages):
        resp = self.invoke(messages)
        for part in resp.content.split(" "):
            yield SimpleNamespace(content=part + " ", usage_metadata=resp.usage_metadata)


class _FakeVectorStore:
    def query(self, query_text, filename, top_k):
        return [{
            "source_id": "S1",
            "filename": filename,
            "page_number": 3,
            "content_type": "text",
            "content": f"Verified clause inside {filename} for {query_text}.",
        }]

    def query_all(self, query_text, top_k):
        return self.query(query_text, "doc_A.pdf", top_k)

    def query_by_pages(self, filename, start_page, end_page, max_chunks):
        return self.query("pages", filename, max_chunks)

    def query_by_section(self, filename, section_keyword, max_chunks):
        return self.query(section_keyword, filename, max_chunks)

    def list_files(self):
        return ["doc_A.pdf", "doc_B.pdf"]

    def chunk_count(self, filename=None):
        return 42

    def build_from_documents(self, documents, filename=""):
        return len(documents)


class _FakeApiChatService:
    def previously_ingested_files(self, user_role=None):
        return ["public_guide.pdf"]

    def list_documents_metadata(self, user_role="public"):
        docs = [
            {"filename": "public_guide.pdf", "department": "general", "classification": "public", "chunk_count": 12}
        ]
        if user_role in {"admin", "hr"}:
            docs.append(
                {"filename": "salary_sheet.pdf", "department": "hr", "classification": "confidential", "chunk_count": 8}
            )
        return docs

    def ingest(self, file_path, filename="", classification=None, department=None):
        time.sleep(0.05)
        return 42

    def ask_result(self, query, chat_history=None, top_k=7, filename=None, user_role="public", session_id=None):
        return AgentQueryResult(
            answer=f"Response for {query} (role={user_role}) [S1].",
            sources=[{"source_id": "S1", "filename": filename or "public_guide.pdf", "content": "Clause 1"}],
            trace={"steps": ["guardrails", "planner", "retrieval", "answer_writer"]},
            cost_info={"total_tokens": 2100, "formatted_usd": "$0.00021", "formatted_inr": "₹0.018"},
        )

    def stream_events(self, query, chat_history=None, top_k=7, filename=None, user_role="public", session_id=None):
        for tok in ["Hello ", "from ", "SSE [S1]."]:
            yield {"event": "token", "data": tok}
        yield {
            "event": "result",
            "data": AgentQueryResult(
                answer="Hello from SSE [S1].",
                sources=[{"source_id": "S1", "filename": "public_guide.pdf", "content": "Clause 1"}],
                trace={"steps": ["guardrails", "answer_writer"]},
                cost_info={"total_tokens": 500, "formatted_usd": "$0.00005", "formatted_inr": "₹0.004"},
            ),
        }


class TestApiAndDecoupling(unittest.TestCase):
    def test_settings_cors_and_defaults(self):
        settings = Settings(allowed_origins="http://localhost:3000, http://localhost:8501 ")
        self.assertEqual(
            settings.cors_origins_list(),
            ["http://localhost:3000", "http://localhost:8501"],
        )
        self.assertEqual(settings.embedding_model, "BAAI/bge-small-en-v1.5")

    def test_ports_conformance(self):
        fake_vs = _FakeVectorStore()
        self.assertIsInstance(fake_vs, VectorStorePort)
        guardrail = NeMoGuardrailService(enable_nemo=False)
        self.assertIsInstance(guardrail, GuardrailPort)
        self.assertTrue(isinstance(NeMoGuardrailService, RBACRegistryPort))

    def test_concurrent_stateless_requests_do_not_bleed_tokens_or_sources(self):
        pipeline = object.__new__(ChatService)
        pipeline.enable_multiagent = True
        pipeline.vectorstore = _FakeVectorStore()
        pipeline.cost_service = CostService(server_hourly_rate_usd=0.0, usd_to_inr_rate=85.0)
        pipeline.llm_model_name = "gemini-flash-lite-latest"
        pipeline.llm = _ThreadAwareFakeLLM()
        pipeline.multiagent_graph = MultiAgentRAGGraph(
            vectorstore=pipeline.vectorstore,
            llm_invoker=pipeline._invoke_llm,
            llm_streamer=pipeline._stream_llm,
            enable_nemo_guardrails=False,
        )

        results = {}

        def _worker(key, filename):
            results[key] = pipeline.ask_result(
                query=f"Check rule for {filename}",
                filename=filename,
                session_id=f"sess_{key}",
            )

        t1 = threading.Thread(target=_worker, args=("A", "doc_A.pdf"))
        t2 = threading.Thread(target=_worker, args=("B", "doc_B.pdf"))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertIn("from A", results["A"].answer)
        self.assertIn("from B", results["B"].answer)
        self.assertEqual(results["A"].sources[0]["filename"], "doc_A.pdf")
        self.assertEqual(results["B"].sources[0]["filename"], "doc_B.pdf")
        self.assertEqual(results["A"].cost_info["total_tokens"], 1100)
        self.assertEqual(results["B"].cost_info["total_tokens"], 2750)

    def test_fastapi_endpoints_and_sse_streaming(self):
        app = create_app(chat_service=_FakeApiChatService())
        with TestClient(app) as client:
            # 1. Health check
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["ready"], True)

            # 2. Role-filtered document listing
            pub_docs = client.get("/api/v1/documents", headers={"X-User-Role": "public"})
            self.assertEqual(pub_docs.status_code, 200)
            self.assertEqual(len(pub_docs.json()["documents"]), 1)

            hr_docs = client.get("/api/v1/documents", headers={"X-User-Role": "hr"})
            self.assertEqual(hr_docs.status_code, 200)
            self.assertEqual(len(hr_docs.json()["documents"]), 2)

            # 3. Synchronous chat
            chat_resp = client.post(
                "/api/v1/chat",
                headers={"X-User-Role": "planner"},
                json={"query": "What is FSI?", "session_id": "next_sess_1"},
            )
            self.assertEqual(chat_resp.status_code, 200)
            body = chat_resp.json()
            self.assertIn("role=planner", body["answer"])
            self.assertEqual(body["cost_info"]["total_tokens"], 2100)
            self.assertEqual(body["session_id"], "next_sess_1")

            # 4. SSE streaming endpoint
            with client.stream(
                "POST",
                "/api/v1/chat/stream",
                headers={"X-User-Role": "public"},
                json={"query": "Stream please", "session_id": "next_sess_2"},
            ) as stream_resp:
                self.assertEqual(stream_resp.status_code, 200)
                raw = "".join(stream_resp.iter_text())
                self.assertIn("event: token", raw)
                self.assertIn("event: metadata", raw)
                self.assertIn("event: done", raw)
                self.assertIn("Hello ", raw)
                self.assertIn('"total_tokens": 500', raw)

    def test_production_middleware_request_id_rate_limit_and_upload_guard(self):
        app = create_app(chat_service=_FakeApiChatService(), rate_limit_rpm=2)
        with TestClient(app) as client:
            # 1. /ready and X-Request-ID header
            ready = client.get("/ready", headers={"X-Request-ID": "trace-abc-123"})
            self.assertEqual(ready.status_code, 200)
            self.assertEqual(ready.headers.get("X-Request-ID"), "trace-abc-123")

            # 2. Unsupported file extension rejected before ingest
            bad_upload = client.post(
                "/api/v1/documents/ingest",
                files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
            )
            self.assertEqual(bad_upload.status_code, 400)

            # 3. Rate limit triggers 429 after 2 requests in 1 minute (1 ingest + 1 chat = 2)
            ok_chat = client.post("/api/v1/chat", json={"query": "One"})
            self.assertEqual(ok_chat.status_code, 200)

            limited_chat = client.post("/api/v1/chat", json={"query": "Two"})
            self.assertEqual(limited_chat.status_code, 429)
            self.assertIn("Retry-After", limited_chat.headers)

    def test_async_background_ingestion_and_job_polling(self):
        app = create_app(chat_service=_FakeApiChatService(), rate_limit_rpm=0)
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/documents/ingest/async",
                headers={"X-User-Role": "planner"},
                files={"file": ("large.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
                data={"classification": "internal", "department": "urban_planning"},
            )
            self.assertEqual(resp.status_code, 202)
            job = resp.json()
            self.assertEqual(job["filename"], "large.pdf")
            job_id = job["job_id"]

            # Poll until background thread finishes
            final_state = None
            for _ in range(25):
                poll = client.get(f"/api/v1/documents/jobs/{job_id}")
                self.assertEqual(poll.status_code, 200)
                final_state = poll.json()
                if final_state["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.05)

            self.assertIsNotNone(final_state)
            self.assertEqual(final_state["status"], "completed")
            self.assertEqual(final_state["chunk_count"], 42)

            missing = client.get("/api/v1/documents/jobs/nonexistent")
            self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()

