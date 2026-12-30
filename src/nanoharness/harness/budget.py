"""KV-cache-aware token/cost circuit breaker, cross-turn QuotaTracker, and doom-loop detector."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

from nanoharness.llm import TokenUsage


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token USD pricing with KV-cache hit discount."""

    input_miss_per_1m: float
    input_hit_per_1m: float
    output_per_1m: float


DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "deepseek-chat": ModelPricing(0.27, 0.07, 1.10),
    "deepseek-reasoner": ModelPricing(0.55, 0.14, 2.19),
    "gpt-4o": ModelPricing(2.50, 1.25, 10.00),
    "gpt-4o-mini": ModelPricing(0.15, 0.075, 0.60),
    "claude-sonnet": ModelPricing(3.00, 0.30, 15.00),
}


class BudgetExceededError(RuntimeError):
    """Raised when a run or shared quota exceeds its configured step, token, or USD cost ceiling."""


class DoomLoopError(RuntimeError):
    """Raised when the agent gets stuck repeating identical calls or consecutive tool errors."""


class QuotaTracker:
    """Thread-safe cumulative token & USD spend tracker shared across turns or concurrent sessions.

    Unlike per-turn `BudgetGuard`, `QuotaTracker` NEVER tracks per-turn step counts or
    tool-call doom-loop fingerprints, so normal multi-turn usage will never trigger false
    `DoomLoopError` or step exhaustion.
    """

    def __init__(
        self,
        *,
        max_total_tokens: int = 500_000,
        max_cost_usd: float = 5.0,
        pricing: dict[str, ModelPricing] | None = None,
    ) -> None:
        """Initialize a thread-safe cumulative quota tracker."""
        self.max_total_tokens = max(100, int(max_total_tokens))
        self.max_cost_usd = max(0.0001, float(max_cost_usd))
        self.pricing = dict(DEFAULT_MODEL_PRICING)
        if pricing:
            self.pricing.update(pricing)
        self._lock = threading.RLock()
        self.usage = TokenUsage()
        self.estimated_cost_usd: float = 0.0

    def _resolve_pricing(self, model: str) -> ModelPricing:
        """Resolve pricing for a model name with prefix fallback."""
        if model in self.pricing:
            return self.pricing[model]
        lower = model.lower()
        for key, price in self.pricing.items():
            if key in lower:
                return price
        return ModelPricing(0.50, 0.10, 1.50)

    def estimate_call_cost(self, model: str, usage: TokenUsage) -> float:
        """Estimate USD cost for a single LLM call using KV-cache hit/miss rates."""
        p = self._resolve_pricing(model)
        cost = (
            (usage.prompt_cache_hit_tokens / 1_000_000.0) * p.input_hit_per_1m
            + (usage.prompt_cache_miss_tokens / 1_000_000.0) * p.input_miss_per_1m
            + (usage.completion_tokens / 1_000_000.0) * p.output_per_1m
        )
        return round(cost, 8)

    def record_usage(self, model: str, usage: TokenUsage) -> float:
        """Atomically add usage/cost and enforce cumulative token and USD ceilings."""
        call_cost = self.estimate_call_cost(model, usage)
        with self._lock:
            self.usage.add(usage)
            self.estimated_cost_usd = round(self.estimated_cost_usd + call_cost, 8)
            if self.usage.total_tokens > self.max_total_tokens:
                raise BudgetExceededError(
                    f"Shared quota token budget exceeded: {self.usage.total_tokens} > {self.max_total_tokens}"
                )
            if self.estimated_cost_usd > self.max_cost_usd:
                raise BudgetExceededError(
                    f"Shared quota cost budget exceeded: ${self.estimated_cost_usd:.5f} > ${self.max_cost_usd:.5f}"
                )
        return call_cost

    def cache_hit_rate(self) -> float:
        """Return overall KV-cache hit ratio across all recorded prompt tokens."""
        with self._lock:
            total_prompt = self.usage.prompt_cache_hit_tokens + self.usage.prompt_cache_miss_tokens
            if total_prompt <= 0:
                return 0.0
            return round(self.usage.prompt_cache_hit_tokens / total_prompt, 4)

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe serializable telemetry snapshot."""
        with self._lock:
            return {
                "usage": self.usage.to_dict(),
                "estimated_cost_usd": round(self.estimated_cost_usd, 6),
                "max_cost_usd": self.max_cost_usd,
                "max_total_tokens": self.max_total_tokens,
                "cache_hit_rate": self.cache_hit_rate(),
            }


class BudgetGuard:
    """Thread-safe per-turn token/cost circuit breaker and doom-loop detector.

    Optionally binds to a shared `QuotaTracker` (or parent `BudgetGuard`) to enforce
    cross-turn cumulative spend caps while keeping step counts and doom-loop fingerprints
    strictly isolated to each turn.
    """

    def __init__(
        self,
        *,
        max_steps: int = 8,
        max_total_tokens: int = 60_000,
        max_cost_usd: float = 0.25,
        max_identical_calls: int = 3,
        max_consecutive_errors: int = 3,
        pricing: dict[str, ModelPricing] | None = None,
        shared_quota: QuotaTracker | "BudgetGuard" | None = None,
    ) -> None:
        """Initialize the per-turn budget and doom-loop guard."""
        self.max_steps = max(1, int(max_steps))
        self.max_total_tokens = max(100, int(max_total_tokens))
        self.max_cost_usd = max(0.0001, float(max_cost_usd))
        self.max_identical_calls = max(2, int(max_identical_calls))
        self.max_consecutive_errors = max(2, int(max_consecutive_errors))
        self.pricing = dict(DEFAULT_MODEL_PRICING)
        if pricing:
            self.pricing.update(pricing)
        self.shared_quota = shared_quota

        self._lock = threading.RLock()
        self.steps: int = 0
        self.usage = TokenUsage()
        self.estimated_cost_usd: float = 0.0
        self.doom_loop_triggers: int = 0
        self._call_counts: dict[str, int] = {}
        self._consecutive_errors: int = 0

    def _resolve_pricing(self, model: str) -> ModelPricing:
        """Resolve pricing for a model name with prefix fallback."""
        if model in self.pricing:
            return self.pricing[model]
        lower = model.lower()
        for key, price in self.pricing.items():
            if key in lower:
                return price
        return ModelPricing(0.50, 0.10, 1.50)

    def estimate_call_cost(self, model: str, usage: TokenUsage) -> float:
        """Estimate USD cost for a single LLM call using KV-cache hit/miss rates."""
        p = self._resolve_pricing(model)
        cost = (
            (usage.prompt_cache_hit_tokens / 1_000_000.0) * p.input_hit_per_1m
            + (usage.prompt_cache_miss_tokens / 1_000_000.0) * p.input_miss_per_1m
            + (usage.completion_tokens / 1_000_000.0) * p.output_per_1m
        )
        return round(cost, 8)

    def record_llm_call(self, model: str, usage: TokenUsage, *, count_step: bool = True) -> None:
        """Record LLM token usage and enforce per-turn plus optional shared quota limits."""
        call_cost = self.estimate_call_cost(model, usage)
        with self._lock:
            if count_step:
                self.steps += 1
            self.usage.add(usage)
            self.estimated_cost_usd = round(self.estimated_cost_usd + call_cost, 8)
            if self.steps > self.max_steps:
                raise BudgetExceededError(f"Step budget exceeded: {self.steps} > {self.max_steps}")
            if self.usage.total_tokens > self.max_total_tokens:
                raise BudgetExceededError(
                    f"Token budget exceeded: {self.usage.total_tokens} > {self.max_total_tokens}"
                )
            if self.estimated_cost_usd > self.max_cost_usd:
                raise BudgetExceededError(
                    f"Cost budget exceeded: ${self.estimated_cost_usd:.5f} > ${self.max_cost_usd:.5f}"
                )

        if self.shared_quota is not None:
            if isinstance(self.shared_quota, QuotaTracker):
                self.shared_quota.record_usage(model, usage)
            else:
                # Forward cumulative token/cost tracking to a shared parent BudgetGuard without incrementing its steps
                self.shared_quota.record_llm_call(model, usage, count_step=False)

    def record_tool_call(self, tool_name: str, arguments: dict[str, Any], *, is_error: bool = False) -> None:
        """Track tool call fingerprints and detect repeated identical calls or error loops."""
        fingerprint = f"{tool_name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"
        with self._lock:
            self._call_counts[fingerprint] = self._call_counts.get(fingerprint, 0) + 1
            if self._call_counts[fingerprint] >= self.max_identical_calls:
                self.doom_loop_triggers += 1
                raise DoomLoopError(
                    f"Doom loop detected: identical tool call '{tool_name}' repeated "
                    f"{self._call_counts[fingerprint]} times."
                )
            if is_error:
                self._consecutive_errors += 1
                if self._consecutive_errors >= self.max_consecutive_errors:
                    self.doom_loop_triggers += 1
                    raise DoomLoopError(
                        f"Doom loop detected: {self._consecutive_errors} consecutive tool errors."
                    )
            else:
                self._consecutive_errors = 0

    def cache_hit_rate(self) -> float:
        """Return overall KV-cache hit ratio across prompt tokens."""
        with self._lock:
            total_prompt = self.usage.prompt_cache_hit_tokens + self.usage.prompt_cache_miss_tokens
            if total_prompt <= 0:
                return 0.0
            return round(self.usage.prompt_cache_hit_tokens / total_prompt, 4)

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe serializable telemetry snapshot of current budget usage."""
        with self._lock:
            return {
                "steps": self.steps,
                "max_steps": self.max_steps,
                "usage": self.usage.to_dict(),
                "estimated_cost_usd": round(self.estimated_cost_usd, 6),
                "max_cost_usd": self.max_cost_usd,
                "cache_hit_rate": self.cache_hit_rate(),
                "doom_loop_triggers": self.doom_loop_triggers,
            }
