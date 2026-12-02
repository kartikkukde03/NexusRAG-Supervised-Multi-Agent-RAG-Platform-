import unittest
from types import SimpleNamespace

from src.services.cost_service import CostService, CostTracker, MODEL_PRICING
from src.chat_service import ChatService as RAGPipeline
from src.orchestration.graph import MultiAgentRAGGraph


class _FakeChatModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.invocations = []

    def __call__(self, messages):
        self.invocations.append(messages)
        if self.responses:
            return self.responses.pop(0)
        return "Verified answer [S1]."

    def invoke(self, messages):
        return SimpleNamespace(
            content=self(messages),
            usage_metadata={"input_tokens": 1500, "output_tokens": 200, "total_tokens": 1700},
        )

    def stream(self, messages):
        yield SimpleNamespace(
            content=self(messages),
            usage_metadata={"input_tokens": 1500, "output_tokens": 200, "total_tokens": 1700},
        )


class _FakeMultiDocVectorStore:
    def query(self, query_text, filename, top_k):
        return [{
            "source_id": "S1",
            "filename": filename,
            "page_number": 1,
            "content_type": "text",
            "content": f"Information regarding {query_text}.",
        }]

    def list_files(self):
        return ["sample.pdf"]


class TestCostTracker(unittest.TestCase):
    def test_gemini_cost_calculation(self):
        service = CostService(server_hourly_rate_usd=0.0, usd_to_inr_rate=85.0)
        breakdown = service.calculate_cost(
            prompt_tokens=2_000,
            completion_tokens=300,
            latency_seconds=1.5,
            model_name="gemini-flash-lite-latest",
        )

        # Gemini rates: 0.075/1M in, 0.30/1M out
        expected_llm_usd = (2000 / 1e6 * 0.075) + (300 / 1e6 * 0.30)
        self.assertAlmostEqual(breakdown.llm_cost_usd, expected_llm_usd, places=7)
        self.assertAlmostEqual(breakdown.total_cost_usd, expected_llm_usd, places=7)
        self.assertAlmostEqual(breakdown.total_cost_inr, expected_llm_usd * 85.0, places=5)
        self.assertIn("$", breakdown.formatted_usd)
        self.assertIn("₹", breakdown.formatted_inr)

    def test_groq_cost_calculation(self):
        service = CostService(server_hourly_rate_usd=0.0, usd_to_inr_rate=85.0)
        breakdown = service.calculate_cost(
            prompt_tokens=1_000,
            completion_tokens=500,
            latency_seconds=0.8,
            model_name="llama-3.3-70b-versatile",
        )

        expected_llm_usd = (1000 / 1e6 * 0.59) + (500 / 1e6 * 0.79)
        self.assertAlmostEqual(breakdown.llm_cost_usd, expected_llm_usd, places=7)

    def test_server_compute_latency_cost_included(self):
        # Server rate: $0.18/hr => $0.00005/sec
        service = CostService(server_hourly_rate_usd=0.18, usd_to_inr_rate=85.0)
        breakdown = service.calculate_cost(
            prompt_tokens=0,
            completion_tokens=0,
            latency_seconds=2.0,
            model_name="gemini-flash-lite-latest",
        )

        expected_compute_usd = (0.18 / 3600.0) * 2.0  # $0.00010
        self.assertAlmostEqual(breakdown.compute_cost_usd, expected_compute_usd, places=6)
        self.assertAlmostEqual(breakdown.total_cost_usd, expected_compute_usd, places=6)
        self.assertAlmostEqual(breakdown.total_cost_inr, expected_compute_usd * 85.0, places=4)

    def test_cost_tracker_accumulator_multiple_calls(self):
        service = CostService(server_hourly_rate_usd=0.05, usd_to_inr_rate=85.0)
        tracker = CostTracker(cost_service=service)

        # Simulate Call 1 (Planner agent)
        tracker.add_tokens(prompt_tokens=200, completion_tokens=50, model_name="gemini-flash-lite-latest")
        # Simulate Call 2 (Writer agent)
        tracker.add_tokens(prompt_tokens=1800, completion_tokens=250, model_name="gemini-flash-lite-latest")

        summary = tracker.finish(latency_seconds=1.2)
        self.assertEqual(summary.prompt_tokens, 2000)
        self.assertEqual(summary.completion_tokens, 300)
        self.assertEqual(summary.total_tokens, 2300)
        self.assertGreater(summary.total_cost_usd, 0.0)
        self.assertGreater(summary.total_cost_inr, 0.0)

    def test_chat_service_attaches_cost_info_to_ask_query(self):
        pipeline = object.__new__(RAGPipeline)
        pipeline.enable_multiagent = True
        pipeline.vectorstore = _FakeMultiDocVectorStore()
        pipeline.cost_service = CostService(server_hourly_rate_usd=0.05, usd_to_inr_rate=85.0)
        pipeline.llm_model_name = "gemini-flash-lite-latest"
        pipeline.llm = _FakeChatModel(["Grounded regulation answer [S1]."])
        pipeline.multiagent_graph = MultiAgentRAGGraph(
            vectorstore=pipeline.vectorstore,
            llm_invoker=pipeline._invoke_llm,
        )

        answer = pipeline.ask("What is the setback?", filename="sample.pdf")
        self.assertIn("Grounded regulation answer", answer)

        cost_info = pipeline.get_last_cost_info()
        self.assertIsInstance(cost_info, dict)
        self.assertIn("total_tokens", cost_info)
        self.assertIn("total_cost_usd", cost_info)
        self.assertIn("total_cost_inr", cost_info)
        self.assertIn("formatted_badge", cost_info)
        self.assertGreater(cost_info["total_tokens"], 0)


if __name__ == "__main__":
    unittest.main()

