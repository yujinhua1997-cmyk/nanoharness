"""Adaptive fast-vs-reasoner model router with simple-lookup guard and error fallback."""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_COMPLEX_KEYWORDS: tuple[str, ...] = (
    "why",
    "compare",
    "tradeoff",
    "root cause",
    "attribution",
    "architect",
    "plan",
    "audit",
    "为什么",
    "归因",
    "对比",
    "权衡",
    "根因",
    "复盘",
    "深度分析",
)

DEFAULT_SIMPLE_LOOKUP_HINTS: tuple[str, ...] = (
    "status",
    "list",
    "show",
    "get ",
    "what is",
    "count",
    "查询",
    "看看",
    "列出",
    "当前状态",
    "余额",
    "明细",
)


@dataclass(frozen=True)
class RouteDecision:
    """Outcome of `ModelRouter.route()`."""

    model: str
    tier: str
    reason: str


class ModelRouter:
    """Routes requests between a fast model and a deeper reasoning model with safe fallback."""

    def __init__(
        self,
        *,
        fast_model: str = "deepseek-chat",
        reasoner_model: str = "deepseek-reasoner",
        complex_keywords: tuple[str, ...] | list[str] | None = None,
        simple_lookup_hints: tuple[str, ...] | list[str] | None = None,
        long_prompt_threshold: int = 240,
    ) -> None:
        """Initialize the adaptive model router."""
        self.fast_model = fast_model
        self.reasoner_model = reasoner_model
        self.complex_keywords = tuple(complex_keywords or DEFAULT_COMPLEX_KEYWORDS)
        self.simple_lookup_hints = tuple(simple_lookup_hints or DEFAULT_SIMPLE_LOOKUP_HINTS)
        self.long_prompt_threshold = max(60, int(long_prompt_threshold))

    def route(self, user_message: str, *, mode: str = "auto") -> RouteDecision:
        """Choose `fast_model` or `reasoner_model` based on mode and message complexity."""
        clean_mode = (mode or "auto").strip().lower()
        if clean_mode == "fast":
            return RouteDecision(model=self.fast_model, tier="fast", reason="Manual fast mode.")
        if clean_mode in ("reasoner", "deep"):
            return RouteDecision(model=self.reasoner_model, tier="reasoner", reason="Manual reasoner mode.")

        text = (user_message or "").strip()
        lower = text.lower()
        matched_complex = [kw for kw in self.complex_keywords if kw in lower]
        matched_simple = [kw for kw in self.simple_lookup_hints if kw in lower]

        # Simple-lookup guard: short lookup queries stay on fast model even if one weak word collides
        if matched_simple and len(text) < 80 and len(matched_complex) <= 1:
            return RouteDecision(
                model=self.fast_model,
                tier="fast",
                reason=f"Simple lookup guard matched '{matched_simple[0]}'.",
            )

        if matched_complex or len(text) >= self.long_prompt_threshold:
            why = (
                f"Complex intent matched '{matched_complex[0]}'."
                if matched_complex
                else f"Long analytical query ({len(text)} chars)."
            )
            return RouteDecision(model=self.reasoner_model, tier="reasoner", reason=why)

        return RouteDecision(model=self.fast_model, tier="fast", reason="Default fast route.")

    def fallback_on_error(self, failed_model: str) -> str | None:
        """Return a fallback model when the primary reasoning model fails."""
        if failed_model == self.reasoner_model and self.fast_model != self.reasoner_model:
            return self.fast_model
        return None
