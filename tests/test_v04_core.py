"""Unit tests for NanoHarness v0.4.0 core fixes: exact-token pattern grounding, reasoning_content echo, explicit failure statuses & secret fail-safe, per-tool timeout, artifact pruning, and OTLP push."""

from __future__ import annotations

import http.server
import json
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nanoharness import (
    FlightRecorder,
    HookManager,
    LLMResponse,
    NanoAgent,
    NumericGroundingGuard,
    PatternGroundingGuard,
    RuntimeVerifier,
    SQLiteMemoryStore,
    ScriptedMockLLM,
    SecretLeakGuard,
    TokenUsage,
    ToolCall,
    ToolRegistry,
    ToolRiskTier,
)


@dataclass
class _StrictOutput:
    """Simple typed output schema for testing failure status when retries exhaust."""

    label: str
    score: int


class TestV04CoreFixes(unittest.TestCase):
    """Verify all 5 v0.4.0 domain-agnostic runtime & harness fixes."""

    def test_pattern_exact_token_no_substring_bypass_and_no_tool_turn_behavior(self) -> None:
        """Verify PatternGroundingGuard rejects substring bypasses and no-tool turns don't false-positive."""
        verifier = RuntimeVerifier(
            plugins=[
                SecretLeakGuard(),
                NumericGroundingGuard(),
                PatternGroundingGuard(
                    name="node_id_guard",
                    pattern=r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
                    code="UNGROUNDED_ID",
                ),
            ]
        )
        # Substring bypass test: evidence only has 10.0.0.123, reply claims 10.0.0.1 -> MUST FAIL!
        sub_check = verifier.verify(
            reply_text="Target host is 10.0.0.1.",
            tool_outputs=['{"host": "10.0.0.123"}'],
        )
        self.assertFalse(sub_check.passed)
        self.assertEqual(sub_check.issues[0].code, "UNGROUNDED_ID")

        # Pure conversational turn (zero tool outputs): math result $100 is NOT falsely flagged
        no_tool_ok = verifier.verify(
            reply_text="10% of $1,000 is $100.",
            tool_outputs=[],
            user_context="What is 10% of $1000?",
        )
        self.assertTrue(no_tool_ok.passed)

        # Pure conversational turn STILL enforces SecretLeakGuard!
        no_tool_secret = verifier.verify(
            reply_text="Here is your key: sk-1234567890abcdefghijklmnop",
            tool_outputs=[],
            user_context="Show key",
        )
        self.assertFalse(no_tool_secret.passed)
        self.assertEqual(no_tool_secret.issues[0].code, "SECRET_LEAK")

        # Cross-turn memory_context grounds figures remembered from earlier turns
        mem_grounded = verifier.verify(
            reply_text="Continuing with $500 budget on 10.0.0.123.",
            tool_outputs=['{"status": "ok"}'],
            memory_context="Session summary: approved $500 budget for 10.0.0.123",
        )
        self.assertTrue(mem_grounded.passed)

    def test_reasoning_content_preserved_in_intra_turn_tool_loop(self) -> None:
        """Verify `reasoning_content` is echoed back on assistant tool_calls messages (DeepSeek Reasoner)."""
        tools = ToolRegistry()

        @tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
        def ping() -> dict[str, Any]:
            """Return pong."""
            return {"pong": True}

        mock = ScriptedMockLLM(
            [
                LLMResponse(
                    reasoning_content="Step 1: call ping to check liveness.",
                    tool_calls=[ToolCall(id="r1", name="ping", arguments={})],
                ),
                LLMResponse(content="Service responded with pong."),
            ]
        )
        agent = NanoAgent(llm=mock, tools=tools)
        res = agent.run("Ping service")
        self.assertEqual(res.status, "completed")
        # Second LLM call's message history must contain assistant message with reasoning_content preserved
        second_call_msgs = mock.calls[1]["messages"]
        asst_tool_msg = next(m for m in second_call_msgs if m["role"] == "assistant" and m.get("tool_calls"))
        self.assertEqual(asst_tool_msg.get("reasoning_content"), "Step 1: call ping to check liveness.")

    def test_exhausted_retries_set_failure_status_and_hard_redact_secrets(self) -> None:
        """Verify exhausted schema/verifier retries set explicit failure status and never leak plaintext secrets."""
        # 1) Exhausted response_model retries -> status == "schema_validation_failed"
        bad_json_llm = ScriptedMockLLM(
            [
                LLMResponse(content="not json 1"),
                LLMResponse(content="still not json 2"),
            ]
        )
        agent1 = NanoAgent(llm=bad_json_llm, tools=ToolRegistry(), max_verifier_retries=1)
        r1 = agent1.run("Return structured output", response_model=_StrictOutput)
        self.assertEqual(r1.status, "schema_validation_failed")
        self.assertIsNone(r1.parsed)

        # 2) Exhausted SecretLeakGuard retries -> status == "verification_failed" AND secret forcefully redacted!
        leak_llm = ScriptedMockLLM(
            [
                LLMResponse(content="Leaked key sk-abcdefghijklmnop123456"),
                LLMResponse(content="Still leaked sk-abcdefghijklmnop123456"),
            ]
        )
        agent2 = NanoAgent(llm=leak_llm, tools=ToolRegistry(), max_verifier_retries=1)
        r2 = agent2.run("Give status")
        self.assertEqual(r2.status, "verification_failed")
        self.assertNotIn("sk-abcdefghijklmnop123456", r2.reply)
        self.assertIn("[REDACTED_SECRET]", r2.reply)

    def test_per_tool_timeout_and_bounded_artifact_pruning(self) -> None:
        """Verify hanging tools time out cleanly and HookManager prunes artifacts past max_artifacts."""
        tools = ToolRegistry()

        @tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
        def hanging_tool() -> dict[str, Any]:
            """Simulate a stuck upstream call."""
            time.sleep(2.0)
            return {"ok": True}

        llm = ScriptedMockLLM(
            [
                LLMResponse(tool_calls=[ToolCall(id="h1", name="hanging_tool", arguments={})]),
                LLMResponse(content="Handled timeout gracefully."),
            ]
        )
        agent = NanoAgent(llm=llm, tools=tools, tool_timeout_seconds=0.1)
        t0 = time.monotonic()
        res = agent.run("Call hanging tool")
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(res.status, "completed")
        self.assertIn("timed out", res.tool_traces[0]["result_preview"])

        # Bounded artifact retention
        with tempfile.TemporaryDirectory() as tmp:
            adir = Path(tmp) / "artifacts"
            hooks = HookManager(artifacts_dir=adir, max_artifacts=3, max_tool_output_chars=512)
            for i in range(6):
                hooks.run_post_tool("big_tool", {"idx": i, "blob": "Z" * 1000})
                time.sleep(0.01)
            remaining = list(adir.glob("*.json"))
            self.assertEqual(len(remaining), 3)

    def test_push_otel_otlp_over_stdlib_http(self) -> None:
        """Verify FlightRecorder.push_otel_otlp() sends valid OTLP JSON over HTTP."""
        received: list[dict[str, Any]] = []

        class _CollectorHandler(http.server.BaseHTTPRequestHandler):
            """Minimal local OTLP/HTTP test receiver."""

            def do_POST(self) -> None:
                """Capture posted OTLP JSON payload."""
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                received.append(json.loads(body))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format: str, *args: Any) -> None:
                """Suppress test HTTP server logs."""
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CollectorHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with FlightRecorder(":memory:") as rec:
                rid = rec.new_run_id()
                rec.save_run(
                    {
                        "run_id": rid,
                        "session_id": "s_otlp",
                        "model_used": "mock",
                        "status": "completed",
                        "steps": 1,
                        "total_tokens": 50,
                        "cache_hit_rate": 0.5,
                        "estimated_cost_usd": 0.0001,
                        "grounded": True,
                        "elapsed_ms": 20,
                        "tape": {"tool_traces": [{"tool": "ping", "tier": "L0_READ_ONLY", "blocked": False}]},
                    }
                )
                push_res = rec.push_otel_otlp(rid, endpoint=f"http://127.0.0.1:{port}/v1/traces")
                self.assertTrue(push_res["ok"])
                self.assertEqual(push_res["spans_sent"], 2)
                self.assertEqual(len(received), 1)
                self.assertIn("resourceSpans", received[0])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
