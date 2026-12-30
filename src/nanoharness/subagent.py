"""Isolated L0 read-only ReAct subagent with parallel prefetch and parent-child span attribution."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from nanoharness.execution import current_tool_context
from nanoharness.harness.hooks import HookManager
from nanoharness.harness.permissions import PermissionGateway, ToolRiskTier
from nanoharness.llm import LLMProvider, TokenUsage
from nanoharness.tools import ToolRegistry


@dataclass
class SubagentResult:
    """Distilled findings and telemetry returned by an isolated subagent run."""

    summary: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    tool_traces: list[dict[str, Any]] = field(default_factory=list)
    tool_outputs: list[str] = field(default_factory=list)
    steps: int = 0


class SubagentRunner:
    """Executes deep read-only investigation inside a clean context window (L0_READ_ONLY)."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        tools: ToolRegistry,
        hooks: HookManager | None = None,
        max_steps: int = 3,
        model: str | None = None,
        denylist: set[str] | None = None,
        parent_permissions: PermissionGateway | None = None,
    ) -> None:
        """Initialize the isolated L0 read-only subagent runner (blocking recursive delegation)."""
        self.llm = llm
        self.tools = tools
        self.hooks = hooks or HookManager()
        self.max_steps = max(1, int(max_steps))
        self.model = model
        self.denylist: set[str] = {"delegate_subagent", *(denylist or ())}
        if parent_permissions:
            self.denylist.update(parent_permissions.denylist)
        self.gateway = PermissionGateway(
            max_allowed_tier=ToolRiskTier.L0_READ_ONLY,
            tier_map=parent_permissions.tier_map if parent_permissions else tools.tier_map(),
            allowlist=parent_permissions.allowlist if parent_permissions else None,
            denylist=self.denylist,
        )

    def _prefetch(self, prefetch_calls: list[tuple[str, dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[str]]:
        """Run optional read-only prefetch tool calls concurrently via a bounded thread pool."""
        if not prefetch_calls:
            return [], []

        def _run_one(item: tuple[str, dict[str, Any]]) -> tuple[dict[str, Any], str]:
            """Execute a single L0 prefetch tool under PermissionGateway and HookManager."""
            tname, targs = item
            perm = self.tools.authorize(tname, self.gateway)
            if not perm.allowed:
                return (
                    {"tool": tname, "arguments": targs, "tier": perm.tier.name, "blocked": True, "agent": "subagent"},
                    f"Blocked: {perm.reason}",
                )
            pre = self.hooks.run_pre_tool(tname, targs)
            if not pre.allowed:
                return (
                    {"tool": tname, "arguments": targs, "tier": perm.tier.name, "blocked": True, "agent": "subagent"},
                    f"Blocked: {pre.reason}",
                )
            raw = self.tools.execute(tname, pre.sanitized_args)
            wrapped, _ = self.hooks.run_post_tool(tname, raw)
            return (
                {
                    "tool": tname,
                    "arguments": pre.sanitized_args,
                    "tier": perm.tier.name,
                    "blocked": False,
                    "result_preview": wrapped[:240],
                    "agent": "subagent",
                },
                wrapped,
            )

        traces: list[dict[str, Any]] = []
        outputs: list[str] = []
        with ThreadPoolExecutor(max_workers=min(4, len(prefetch_calls))) as pool:
            for tr, out in pool.map(_run_one, prefetch_calls):
                traces.append(tr)
                outputs.append(out)
        return traces, outputs

    def run(
        self,
        *,
        task: str,
        prefetch_calls: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> SubagentResult:
        """Run an isolated L0 read-only ReAct investigation and return distilled evidence."""
        traces, outputs = self._prefetch(list(prefetch_calls or []))
        total_usage = TokenUsage()

        sys_prompt = (
            "You are an isolated L0 read-only research subagent. "
            "Gather exact evidence using only read-only tools and return a concise, factual brief. "
            "Never fabricate numbers, IDs, addresses, or indicators."
        )
        user_body = task
        if outputs:
            user_body += "\n\nPrefetched evidence:\n" + "\n".join(outputs)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_body},
        ]
        l0_schemas = [
            s
            for s in self.tools.to_openai_tools(max_tier=ToolRiskTier.L0_READ_ONLY)
            if self.tools.authorize(s["function"]["name"], self.gateway).allowed
        ]
        steps = 0
        final_text = ""

        context = current_tool_context()
        for _ in range(self.max_steps):
            if context and context.cancelled():
                break
            steps += 1
            resp = self.llm.chat(
                messages=messages,
                tools=l0_schemas if l0_schemas else None,
                model=self.model,
                temperature=0.1,
            )
            total_usage.add(resp.usage)
            if not resp.tool_calls:
                final_text = resp.content.strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.raw_arguments or "{}"},
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )
            for tc in resp.tool_calls:
                if context and context.cancelled():
                    break
                perm = self.tools.authorize(tc.name, self.gateway)
                if not perm.allowed:
                    msg = f"Permission denied in L0 subagent: {perm.reason}"
                    traces.append(
                        {"tool": tc.name, "arguments": tc.arguments, "tier": perm.tier.name, "blocked": True, "agent": "subagent"}
                    )
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": msg})
                    continue

                pre = self.hooks.run_pre_tool(tc.name, tc.arguments)
                if not pre.allowed:
                    traces.append(
                        {"tool": tc.name, "arguments": tc.arguments, "tier": perm.tier.name, "blocked": True, "agent": "subagent"}
                    )
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": pre.reason})
                    continue

                raw = self.tools.execute(tc.name, pre.sanitized_args)
                wrapped, _ = self.hooks.run_post_tool(tc.name, raw)
                outputs.append(wrapped)
                traces.append(
                    {
                        "tool": tc.name,
                        "arguments": pre.sanitized_args,
                        "tier": perm.tier.name,
                        "blocked": False,
                        "result_preview": wrapped[:240],
                        "agent": "subagent",
                    }
                )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": wrapped})

        return SubagentResult(
            summary=final_text or "Subagent reached max steps without final summary.",
            usage=total_usage,
            tool_traces=traces,
            tool_outputs=outputs,
            steps=steps,
        )
