"""
src/services/cost_service.py

Cost and Token Tracking Engine for NexusRAG.
Calculates both:
  1. LLM API token costs (Google Gemini, Groq, fallback models)
  2. Server compute / local infrastructure hosting costs based on query latency
Supports conversion between USD ($) and Indian Rupees (INR, ₹).
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Dict, Optional


# ── Pricing Tables (Cost per 1,000,000 tokens in USD) ─────────────────────────
# Sources: Google AI Studio & Groq official pricing tables
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    # Google Gemini Flash Lite
    "gemini-flash-lite-latest": {
        "input_per_m": 0.075,
        "output_per_m": 0.300,
    },
    # Google Gemini 1.5 Flash
    "gemini-1.5-flash": {
        "input_per_m": 0.075,
        "output_per_m": 0.300,
    },
    # Google Gemini 1.5 Pro
    "gemini-1.5-pro": {
        "input_per_m": 1.250,
        "output_per_m": 5.000,
    },
    # Groq Llama 3.3 70B Versatile
    "llama-3.3-70b-versatile": {
        "input_per_m": 0.590,
        "output_per_m": 0.790,
    },
    # Groq OpenAI GPT-OSS 120B
    "openai/gpt-oss-120b": {
        "input_per_m": 0.590,
        "output_per_m": 0.790,
    },
    # Default fallback rate
    "default": {
        "input_per_m": 0.100,
        "output_per_m": 0.400,
    },
}

# Standard Currency Exchange Rate: 1 USD ≈ 85.0 INR
DEFAULT_USD_TO_INR = 85.0

# Server compute hourly cost in USD:
# Default is $0.05/hr (typical 4 vCPU, 8GB RAM Cloud VM on Hetzner/DigitalOcean)
# Set to 0.0 in .env (SERVER_HOURLY_RATE_USD=0.0) if only running on a personal laptop.
DEFAULT_SERVER_HOURLY_RATE_USD = 0.05


@dataclass
class QueryCostBreakdown:
    """Detailed financial and performance metrics for a single executed query."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model_name: str = "gemini-flash-lite-latest"
    latency_seconds: float = 0.0
    
    # Costs in USD ($)
    llm_cost_usd: float = 0.0
    compute_cost_usd: float = 0.0
    total_cost_usd: float = 0.0

    # Costs in INR (₹)
    llm_cost_inr: float = 0.0
    compute_cost_inr: float = 0.0
    total_cost_inr: float = 0.0

    # Formatted human-readable strings
    formatted_usd: str = "$0.00000"
    formatted_inr: str = "₹0.000"
    formatted_badge: str = "$0.00000 (₹0.00)"

    def to_dict(self) -> Dict[str, object]:
        """Convert metrics to a serializable dictionary for UI and traces."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "model_name": self.model_name,
            "latency_seconds": round(self.latency_seconds, 3),
            "llm_cost_usd": self.llm_cost_usd,
            "compute_cost_usd": self.compute_cost_usd,
            "total_cost_usd": self.total_cost_usd,
            "llm_cost_inr": self.llm_cost_inr,
            "compute_cost_inr": self.compute_cost_inr,
            "total_cost_inr": self.total_cost_inr,
            "formatted_usd": self.formatted_usd,
            "formatted_inr": self.formatted_inr,
            "formatted_badge": self.formatted_badge,
        }


class CostService:
    """
    Service responsible for calculating LLM token costs and server compute costs.
    """

    def __init__(
        self,
        server_hourly_rate_usd: Optional[float] = None,
        usd_to_inr_rate: float = DEFAULT_USD_TO_INR,
    ):
        if server_hourly_rate_usd is not None:
            self.server_hourly_rate_usd = server_hourly_rate_usd
        else:
            env_val = os.getenv("SERVER_HOURLY_RATE_USD")
            self.server_hourly_rate_usd = (
                float(env_val) if env_val is not None else DEFAULT_SERVER_HOURLY_RATE_USD
            )

        self.usd_to_inr = float(os.getenv("USD_TO_INR_RATE", usd_to_inr_rate))

    def _get_pricing(self, model_name: str) -> Dict[str, float]:
        """Lookup pricing for a model with graceful substring matching."""
        name_lower = model_name.lower()
        for key, rates in MODEL_PRICING.items():
            if key in name_lower or name_lower in key:
                return rates
        if "gemini" in name_lower:
            return MODEL_PRICING["gemini-flash-lite-latest"]
        if "llama" in name_lower or "groq" in name_lower:
            return MODEL_PRICING["llama-3.3-70b-versatile"]
        return MODEL_PRICING["default"]

    def calculate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        latency_seconds: float,
        model_name: str = "gemini-flash-lite-latest",
    ) -> QueryCostBreakdown:
        """
        Calculate complete query cost combining LLM tokens and server compute latency.
        """
        rates = self._get_pricing(model_name)
        total_tokens = prompt_tokens + completion_tokens

        # 1. LLM API Token Cost: (Tokens / 1,000,000) * price_per_million
        llm_input_cost = (prompt_tokens / 1_000_000.0) * rates["input_per_m"]
        llm_output_cost = (completion_tokens / 1_000_000.0) * rates["output_per_m"]
        llm_cost_usd = llm_input_cost + llm_output_cost

        # 2. Server Compute Hosting Cost: (Hourly Rate / 3600 seconds) * Query Latency
        compute_cost_usd = (self.server_hourly_rate_usd / 3600.0) * max(0.0, latency_seconds)

        # 3. Total Cost
        total_cost_usd = llm_cost_usd + compute_cost_usd

        # 4. Convert to INR
        llm_cost_inr = llm_cost_usd * self.usd_to_inr
        compute_cost_inr = compute_cost_usd * self.usd_to_inr
        total_cost_inr = total_cost_usd * self.usd_to_inr

        # 5. Format human-friendly strings
        formatted_usd = f"${total_cost_usd:.5f}" if total_cost_usd < 0.01 else f"${total_cost_usd:.4f}"
        
        # Format INR: show in rupees or paise if under ₹0.10
        if total_cost_inr < 0.01:
            formatted_inr = f"₹{total_cost_inr:.4f}"
        elif total_cost_inr < 1.0:
            formatted_inr = f"₹{total_cost_inr:.3f} ({total_cost_inr * 100:.1f}p)"
        else:
            formatted_inr = f"₹{total_cost_inr:.2f}"

        formatted_badge = f"{formatted_usd} ({formatted_inr})"

        return QueryCostBreakdown(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model_name=model_name,
            latency_seconds=latency_seconds,
            llm_cost_usd=llm_cost_usd,
            compute_cost_usd=compute_cost_usd,
            total_cost_usd=total_cost_usd,
            llm_cost_inr=llm_cost_inr,
            compute_cost_inr=compute_cost_inr,
            total_cost_inr=total_cost_inr,
            formatted_usd=formatted_usd,
            formatted_inr=formatted_inr,
            formatted_badge=formatted_badge,
        )


class CostTracker:
    """
    Session/query accumulator. Tracks multiple LLM calls during one query turn
    and computes the final cost when the query finishes.
    """

    def __init__(self, cost_service: Optional[CostService] = None):
        self.service = cost_service or CostService()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.model_name = "gemini-flash-lite-latest"
        self.llm_call_count = 0
        self._lock = threading.Lock()

    def add_tokens(self, prompt_tokens: int, completion_tokens: int, model_name: str = ""):
        """Thread-safely accumulate token counts from an LLM invocation."""
        with self._lock:
            self.prompt_tokens += max(0, prompt_tokens)
            self.completion_tokens += max(0, completion_tokens)
            self.llm_call_count += 1
            if model_name:
                self.model_name = model_name

    def finish(self, latency_seconds: float) -> QueryCostBreakdown:
        """Calculate final costs for this query turn."""
        with self._lock:
            prompt_tokens = self.prompt_tokens
            completion_tokens = self.completion_tokens
            model_name = self.model_name
        return self.service.calculate_cost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_seconds=latency_seconds,
            model_name=model_name,
        )

