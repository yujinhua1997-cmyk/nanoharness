"""Unit tests for NanoHarness v0.3.0 hardening: SQLite WAL/concurrency, MCPClient thread-safety/timeout, L3 HMAC anti-replay, response_model, and nested OTel subagent spans."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nanoharness import (
    BudgetGuard,
    FlightRecorder,
    LLMResponse,
    MCPClient,
    NanoAgent,
    SQLiteCheckpointStore,
    SQLiteMemoryStore,
    ScriptedMockLLM,
    TokenUsage,
    ToolCall,
    ToolRegistry,
    ToolRiskTier,
)


@dataclass
class _TriageVerdict:
    """Typed dataclass used to verify `NanoAgent.run(response_model=...)` validation and hydration."""

    alert_id: str
    severity: str
    confidence_score: int
    requires_block: bool


class TestV03Hardening(unittest.TestCase):
    """Verify production hardening across SQLite, MCPClient, L3 HMAC, response_model, and OTel subagent spans."""

    def test_sqlite_wal_mode_concurrent_writes_and_context_cleanup(self) -> None:
        """Verify WAL journal mode, thread-safe concurrent writes, and clean close with zero warnings."""
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "concurrent.db"
            with SQLiteMemoryStore(db_file) as mem, FlightRecorder(db_file) as rec, SQLiteCheckpointStore(db_file) as ckpt:
                # Confirm WAL mode enabled on file DB
                check_conn = sqlite3.connect(db_file)
                try:
                    mode = check_conn.execute("PRAGMA journal_mode").fetchone()[0]
                finally:
                    check_conn.close()
                self.assertEqual(str(mode).lower(), "wal")

                # Hammer concurrent writes across 8 threads
                def _worker(i: int) -> None:
                    """Write simultaneously to memory, recorder, and checkpoint tables."""
                    mem.upsert_memory(mem_key=f"k_{i}", mem_value=f"val_{i}", layer="episodic")
                    rec.save_run(
                        {
                            "run_id": f"r_{i}",
                            "session_id": "s_conc",
                            "model_used": "mock",
                            "status": "completed",
                            "steps": 1,
                            "total_tokens": 100,
                            "cache_hit_rate": 0.5,
                            "estimated_cost_usd": 0.0001,
                            "grounded": True,
                            "elapsed_ms": 10,
                            "tape": {},
                        }
                    )
                    ckpt.save_side_effect("wf_conc", f"eff_{i}", {"i": i})

                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(_worker, range(16)))

                self.assertEqual(len(mem.list_memories(layer="episodic")), 16)
                self.assertEqual(len(rec.list_runs(limit=20)), 16)
                self.assertEqual(len(ckpt.list_side_effects("wf_conc")), 16)

    def test_mcp_client_concurrent_stdio_multiplexing_and_timeout(self) -> None:
        """Verify stdio MCPClient handles concurrent requests, stray stdout noise, and RPC timeouts."""
        server_script = r"""
import json, sys, time
print("noisy non-json startup log", flush=True)
for line in sys.stdin:
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05"}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": [
            {"name": "echo", "description": "echo", "inputSchema": {"type": "object"}},
            {"name": "hang", "description": "hang", "inputSchema": {"type": "object"}},
        ]}}
    elif method == "tools/call":
        name = req["params"]["name"]
        args = req["params"]["arguments"]
        if name == "hang":
            time.sleep(2.0)
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"isError": False, "content": [{"type": "text", "text": json.dumps({"echoed": args})}]}}
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "not found"}}
    print(json.dumps(resp), flush=True)
"""
        with MCPClient(command=[sys.executable, "-c", server_script], timeout=0.25) as client:
            # 1) 4 concurrent calls must each get back their exact own argument without frame interleaving
            with ThreadPoolExecutor(max_workers=4) as pool:
                outs = list(pool.map(lambda i: client.call_tool("echo", {"n": i}), range(4)))
            self.assertEqual([o["echoed"]["n"] for o in outs], [0, 1, 2, 3])

            # 2) Hanging tool must raise TimeoutError instead of deadlocking forever
            with self.assertRaises(TimeoutError):
                client.call_tool("hang", {})

    def test_l3_pending_action_hmac_tamper_expiry_and_anti_replay(self) -> None:
        """Verify L3 PendingAction rejects tampered args, expired approvals, and replay attempts."""
        tools = ToolRegistry()
        executed_ips: list[str] = []

        @tools.tool(tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
        def block_ip(ip: str) -> dict[str, Any]:
            """Block an IP on the edge firewall."""
            executed_ips.append(ip)
            return {"blocked": ip}

        llm = ScriptedMockLLM(
            [
                LLMResponse(tool_calls=[ToolCall(id="l3_1", name="block_ip", arguments={"ip": "185.220.101.42"})]),
                LLMResponse(content="Proposal created for 185.220.101.42."),
            ]
        )
        agent = NanoAgent(llm=llm, tools=tools, l3_approval_ttl_seconds=60)
        res = agent.run("Block 185.220.101.42")
        self.assertEqual(len(res.pending_actions), 1)
        prop = res.pending_actions[0]
        self.assertTrue(bool(prop.signature))

        # 1) Tampering arguments fails HMAC check
        tampered = prop.to_dict()
        tampered["arguments"] = {"ip": "8.8.8.8"}
        bad_tamper = agent.execute_confirmed_action(tampered)
        self.assertFalse(bad_tamper["executed"])
        self.assertIn("signature verification failed", bad_tamper["error"])
        self.assertEqual(executed_ips, [])

        # 2) Expired approval fails TTL check
        bad_exp = agent.execute_confirmed_action(prop, now_ts=prop.expires_at + 10)
        self.assertFalse(bad_exp["executed"])
        self.assertIn("expired", bad_exp["error"])

        # 3) First legitimate execution succeeds
        good = agent.execute_confirmed_action(prop)
        self.assertTrue(good["executed"])
        self.assertEqual(executed_ips, ["185.220.101.42"])

        # 4) Replay of the same proposal is blocked!
        replay = agent.execute_confirmed_action(prop)
        self.assertFalse(replay["executed"])
        self.assertIn("replay blocked", replay["error"])
        self.assertEqual(executed_ips, ["185.220.101.42"])

    def test_typed_response_model_retry_and_nested_subagent_otel_spans(self) -> None:
        """Verify typed `response_model` coercion/retry, shared BudgetGuard, and 3-level nested OTel spans."""
        tools = ToolRegistry()

        @tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
        def fetch_ioc(alert_id: str) -> dict[str, Any]:
            """Return SIEM telemetry."""
            return {"alert_id": alert_id, "src_ip": "185.220.101.42", "severity": "critical"}

        # Scripted sequence:
        # 1) Main calls delegate_subagent -> 2) Subagent calls fetch_ioc -> 3) Subagent summarizes
        # 4) Main outputs invalid non-JSON -> 5) Main retries with valid JSON (with string "95" coerced to int)
        llm = ScriptedMockLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="m1", name="delegate_subagent", arguments={"task": "Inspect ALT-7"})],
                    usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
                ),
                LLMResponse(
                    tool_calls=[ToolCall(id="s1", name="fetch_ioc", arguments={"alert_id": "ALT-7"})],
                    usage=TokenUsage(prompt_tokens=80, completion_tokens=15, total_tokens=95),
                ),
                LLMResponse(
                    content="Subagent confirmed ALT-7 from 185.220.101.42 is critical.",
                    usage=TokenUsage(prompt_tokens=110, completion_tokens=20, total_tokens=130),
                ),
                LLMResponse(
                    content="NOT VALID JSON",
                    usage=TokenUsage(prompt_tokens=150, completion_tokens=10, total_tokens=160),
                ),
                LLMResponse(
                    content=json.dumps(
                        {
                            "alert_id": "ALT-7",
                            "severity": "critical",
                            "confidence_score": "95",
                            "requires_block": "true",
                        }
                    ),
                    usage=TokenUsage(prompt_tokens=180, completion_tokens=30, total_tokens=210),
                ),
            ]
        )

        with FlightRecorder(":memory:") as recorder:
            shared_budget = BudgetGuard(max_steps=10, max_cost_usd=1.0)
            agent = NanoAgent(
                llm=llm,
                tools=tools,
                recorder=recorder,
                shared_budget=shared_budget,
                enable_builtin_subagent_tool=True,
                max_verifier_retries=1,
            )
            res = agent.run("Triage ALT-7", response_model=_TriageVerdict)

            # Typed dataclass hydrated with coerced int & bool
            self.assertIsInstance(res.parsed, _TriageVerdict)
            self.assertEqual(res.parsed.alert_id, "ALT-7")
            self.assertEqual(res.parsed.confidence_score, 95)
            self.assertIs(res.parsed.requires_block, True)

            # Shared budget folded BOTH main (120+160+210=490) AND subagent (95+130=225) tokens = 715
            self.assertEqual(shared_budget.usage.total_tokens, 715)

            # OTel 1.28.0 span tree has 3 levels: invoke_agent -> invoke_subagent -> execute_tool (fetch_ioc)
            otel = recorder.export_otel_spans(res.run_id)
            spans = otel["spans"]
            self.assertEqual(len(spans), 3)
            root_span = spans[0]
            sub_span = spans[1]
            child_tool_span = spans[2]
            self.assertEqual(root_span["attributes"]["gen_ai.operation.name"], "invoke_agent")
            self.assertEqual(sub_span["attributes"]["gen_ai.operation.name"], "invoke_subagent")
            self.assertEqual(sub_span["parent_span_id"], root_span["span_id"])
            self.assertEqual(child_tool_span["attributes"]["gen_ai.tool.name"], "fetch_ioc")
            self.assertEqual(child_tool_span["parent_span_id"], sub_span["span_id"])


if __name__ == "__main__":
    unittest.main()
