"""Regression tests for NanoHarness v0.3.1 bug fixes and optional dense embedding hook."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nanoharness import (
    LLMResponse,
    NanoAgent,
    QuotaTracker,
    SQLiteMemoryStore,
    ScriptedMockLLM,
    TokenUsage,
    ToolCall,
    ToolRegistry,
    ToolRiskTier,
)


@dataclass
class _IOCItem:
    """Nested indicator dataclass."""

    indicator: str
    kind: str


@dataclass
class _ContainmentRule:
    """Nested firewall rule dataclass."""

    ip: str
    port: int


@dataclass
class _IncidentBrief:
    """Outer structured response model containing nested dataclass, list[Dataclass], and Optional[Dataclass]."""

    alert_id: str
    primary_rule: _ContainmentRule
    iocs: list[_IOCItem]
    fallback_rule: _ContainmentRule | None = None


class TestV031BugFixes(unittest.TestCase):
    """Verify every v0.3.1 bug fix and optional embedding hook."""

    def test_subagent_blocks_recursive_delegate_subagent(self) -> None:
        """Verify subagents never receive `delegate_subagent` schema and are blocked if they call it anyway."""
        tools = ToolRegistry()

        @tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
        def read_log(q: str) -> dict[str, Any]:
            """Read-only log lookup."""
            return {"q": q, "hits": 1}

        seen_subagent_tool_names: list[list[str]] = []

        def _handler(_msgs: list[dict[str, Any]], tool_schemas: Any, _model: str) -> LLMResponse:
            """Capture schemas exposed to subagent and attempt a forbidden recursive call."""
            names = [t["function"]["name"] for t in (tool_schemas or [])]
            seen_subagent_tool_names.append(names)
            if len(seen_subagent_tool_names) == 1:
                return LLMResponse(
                    tool_calls=[ToolCall(id="rec_1", name="delegate_subagent", arguments={"task": "recurse forever"})]
                )
            return LLMResponse(content="Stopped recursion cleanly.")

        agent = NanoAgent(
            llm=ScriptedMockLLM(_handler),
            tools=tools,
            enable_builtin_subagent_tool=True,
        )
        sub_res = agent.delegate_subagent(task="Inspect logs")
        # 1) `delegate_subagent` must NOT appear in schemas exposed to subagent
        self.assertNotIn("delegate_subagent", seen_subagent_tool_names[0])
        self.assertIn("read_log", seen_subagent_tool_names[0])
        # 2) Even if subagent hallucinates calling `delegate_subagent`, PermissionGateway hard-blocks it!
        self.assertEqual(len(sub_res.tool_traces), 1)
        self.assertTrue(sub_res.tool_traces[0]["blocked"])

    def test_shared_quota_avoids_cross_turn_false_doom_loop(self) -> None:
        """Verify `QuotaTracker` accumulates multi-turn tokens/cost without triggering cross-turn DoomLoopError."""
        tools = ToolRegistry()

        @tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
        def get_status() -> dict[str, Any]:
            """Return service health."""
            return {"ok": True}

        quota = QuotaTracker(max_total_tokens=10_000, max_cost_usd=1.0)
        # Turn 1 calls get_status twice; Turn 2 calls get_status twice again (total 4 > max_identical_calls=3)
        # Must NOT raise DoomLoopError because each turn gets a fresh per-turn guard!
        responses = [
            LLMResponse(
                tool_calls=[ToolCall(id="t1a", name="get_status", arguments={})],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="t1b", name="get_status", arguments={})],
                usage=TokenUsage(prompt_tokens=120, completion_tokens=20, total_tokens=140),
            ),
            LLMResponse(
                content="Turn 1 ok.",
                usage=TokenUsage(prompt_tokens=130, completion_tokens=10, total_tokens=140),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="t2a", name="get_status", arguments={})],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="t2b", name="get_status", arguments={})],
                usage=TokenUsage(prompt_tokens=120, completion_tokens=20, total_tokens=140),
            ),
            LLMResponse(
                content="Turn 2 ok.",
                usage=TokenUsage(prompt_tokens=130, completion_tokens=10, total_tokens=140),
            ),
        ]
        agent = NanoAgent(llm=ScriptedMockLLM(responses), tools=tools, shared_quota=quota, max_steps=4)
        r1 = agent.run("Check status turn 1")
        r2 = agent.run("Check status turn 2")
        self.assertEqual(r1.status, "completed")
        self.assertEqual(r2.status, "completed")
        self.assertEqual(quota.usage.total_tokens, 800)

    def test_persistent_l3_proposals_survive_server_restart(self) -> None:
        """Verify SQLite-backed L3 proposals survive process restarts and still block replays."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "agent.db"
            executed: list[str] = []

            def _make_tools() -> ToolRegistry:
                """Create fresh tool registry bound to `executed`."""
                reg = ToolRegistry()

                @reg.tool(tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
                def block_ip(ip: str) -> dict[str, Any]:
                    """Block an IP."""
                    executed.append(ip)
                    return {"blocked": ip}

                return reg

            secret = "stable-prod-hmac-secret-123"
            # Instance 1 issues the L3 proposal and exits (simulating server restart)
            with SQLiteMemoryStore(db_path) as mem1:
                llm1 = ScriptedMockLLM(
                    [
                        LLMResponse(tool_calls=[ToolCall(id="p1", name="block_ip", arguments={"ip": "185.220.101.42"})]),
                        LLMResponse(content="Pending approval for 185.220.101.42."),
                    ]
                )
                agent1 = NanoAgent(llm=llm1, tools=_make_tools(), memory=mem1, approval_secret=secret)
                res = agent1.run("Block 185.220.101.42")
                proposal_payload = res.pending_actions[0].to_dict()

            # Instance 2 starts fresh after restart using the same SQLite DB + approval_secret
            with SQLiteMemoryStore(db_path) as mem2:
                agent2 = NanoAgent(llm=ScriptedMockLLM([]), tools=_make_tools(), memory=mem2, approval_secret=secret)
                first = agent2.execute_confirmed_action(proposal_payload)
                self.assertTrue(first["executed"])
                self.assertEqual(executed, ["185.220.101.42"])

                # Replay on Instance 2 is atomically blocked by SQLite `consumed = 1`
                second = agent2.execute_confirmed_action(proposal_payload)
                self.assertFalse(second["executed"])
                self.assertIn("replay blocked", second["error"])

    def test_nested_dataclass_response_model_recursive_hydration(self) -> None:
        """Verify nested `dataclass`, `list[Dataclass]`, and `Optional[Dataclass]` are recursively instantiated."""
        payload = {
            "alert_id": "ALT-900",
            "primary_rule": {"ip": "185.220.101.42", "port": "443"},
            "iocs": [
                {"indicator": "185.220.101.42", "kind": "ipv4"},
                {"indicator": "CVE-2024-3094", "kind": "cve"},
            ],
            "fallback_rule": {"ip": "10.0.0.9", "port": 22},
        }
        agent = NanoAgent(llm=ScriptedMockLLM([LLMResponse(content=json.dumps(payload))]), tools=ToolRegistry())
        res = agent.run("Return incident brief for ALT-900", response_model=_IncidentBrief)
        brief = res.parsed
        self.assertIsInstance(brief, _IncidentBrief)
        self.assertIsInstance(brief.primary_rule, _ContainmentRule)
        self.assertEqual(brief.primary_rule.ip, "185.220.101.42")
        self.assertEqual(brief.primary_rule.port, 443)
        self.assertEqual(len(brief.iocs), 2)
        self.assertIsInstance(brief.iocs[0], _IOCItem)
        self.assertEqual(brief.iocs[1].indicator, "CVE-2024-3094")
        self.assertIsInstance(brief.fallback_rule, _ContainmentRule)
        assert brief.fallback_rule is not None
        self.assertEqual(brief.fallback_rule.port, 22)

    def test_memory_optional_embedding_fn_cross_lingual_rrf(self) -> None:
        """Verify optional `embedding_fn` enables cross-lingual dense cosine recall inside RRF."""

        def _toy_embed(text: str) -> list[float]:
            """Map semantically equivalent English/Chinese security phrases to identical dense vectors."""
            low = text.lower()
            if "lateral movement" in low or "横向移动" in low:
                return [1.0, 0.0, 0.0]
            if "ransomware" in low or "勒索" in low:
                return [0.0, 1.0, 0.0]
            return [0.0, 0.0, 1.0]

        with SQLiteMemoryStore(":memory:", embedding_fn=_toy_embed) as mem:
            mem.upsert_memory(
                mem_key="edr_playbook_1",
                mem_value="Isolate subnet when SMB lateral movement is detected.",
                layer="procedural",
            )
            mem.upsert_memory(
                mem_key="edr_playbook_2",
                mem_value="Snapshot memory on ransomware encryption spikes.",
                layer="procedural",
            )
            # Zero lexical overlap between Chinese query "横向移动" and English doc "lateral movement"
            hits = mem.search_memories("横向移动", limit=3)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0]["mem_key"], "edr_playbook_1")


if __name__ == "__main__":
    unittest.main()
