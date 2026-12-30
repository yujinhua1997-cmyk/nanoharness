"""Regression coverage for permissions, output handling and SQLite durability."""
import json
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from unittest.mock import patch

from nanoharness import (
    FlightRecorder, LLMResponse, MCPServer, NanoAgent, PermissionGateway,
    SQLiteCheckpointStore, SQLiteMemoryStore, ScriptedMockLLM, StepUnresolvedError,
    ToolCall, ToolRegistry, ToolRiskTier, WorkflowContext,
)
from nanoharness.workflow import WorkflowRunState


def call_model():
    return ScriptedMockLLM([
        LLMResponse(tool_calls=[ToolCall(id="c", name="action", arguments={})]),
        LLMResponse(content="ok"),
    ])


def context(store):
    return WorkflowContext(run=WorkflowRunState("r", "running"), store=store, node_name="n")


class ReleaseSafety(unittest.TestCase):
    def test_late_registration_and_revocation(self):
        tools = ToolRegistry()
        calls = []
        agent = NanoAgent(llm=call_model(), tools=tools)
        server = MCPServer(tools=tools)
        definition = tools.register(lambda: calls.append(True), name="action",
                                    tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
        with self.assertRaises(ValueError):
            tools.register(lambda: None, name="action")
        with self.assertRaises(FrozenInstanceError):
            definition.tier = ToolRiskTier.L0_READ_ONLY
        result = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": "action", "arguments": {}}})
        self.assertTrue(result["result"]["isError"])
        proposal, = agent.run("test").pending_actions
        agent.permissions.denylist.add("action")
        self.assertFalse(agent.execute_confirmed_action(proposal)["executed"])
        self.assertEqual(calls, [])

    def test_registry_floor_and_parent_policy(self):
        self.assertFalse(PermissionGateway().check("missing").allowed)
        calls = []
        tools = ToolRegistry()
        tools.register(lambda: calls.append(True), name="action")
        policy = PermissionGateway(tier_map={"action": ToolRiskTier.L3_CONFIRM_REQUIRED})
        agent = NanoAgent(llm=call_model(), tools=tools, permissions=policy)
        child = agent.delegate_subagent(task="test", prefetch_calls=[("action", {})])
        self.assertTrue(all(t["blocked"] for t in child.tool_traces))
        self.assertEqual(calls, [])
        protected = ToolRegistry()
        protected.register(lambda: None, name="action", tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
        low = PermissionGateway(tier_map=tools.tier_map())
        self.assertTrue(protected.authorize("action", low).requires_confirmation)

    def test_verification_precedes_construction_and_retry(self):
        constructed = []
        @dataclass
        class Answer:
            text: str

            def __post_init__(self):
                constructed.append(self.text)

        marker = "sk-" + "x" * 20
        raw = json.dumps({"text": marker}).replace("sk-", r"sk\u002d")
        for retry in (False, True):
            replies = [LLMResponse(content=raw)]
            if retry:
                replies.append(LLMResponse(content='{"text":"safe"}'))
            llm = ScriptedMockLLM(replies)
            agent = NanoAgent(llm=llm, tools=ToolRegistry(), max_verifier_retries=int(retry))
            res = agent.run("test", response_model=Answer)
            self.assertNotIn(marker, res.reply)
            if retry:
                self.assertEqual(res.parsed.text, "safe")
                self.assertEqual(constructed, ["safe"])
            else:
                self.assertEqual(res.status, "verification_failed")
                self.assertIsNone(res.parsed)
                self.assertEqual(constructed, [])

    def test_recorder_redacts_both_sinks_without_mutating_approval(self):
        marker = "sk-" + "x" * 20
        tools = ToolRegistry()
        tools.register(lambda: True, name="action", tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
        with tempfile.TemporaryDirectory() as tmp, FlightRecorder(tapes_dir=Path(tmp)) as recorder:
            agent = NanoAgent(llm=call_model(), tools=tools, recorder=recorder)
            result = agent.run(marker)
            proposal, = result.pending_actions
            for data in (json.dumps(recorder.get_run(result.run_id)), (Path(tmp) / "tapes.jsonl").read_text()):
                self.assertNotIn(marker, data)
                self.assertNotIn(proposal.signature, data)
            self.assertTrue(agent.execute_confirmed_action(proposal)["executed"])

    def test_claim_is_visible_across_connections_without_holding_writer_lock(self):
        started, finish = threading.Event(), threading.Event()

        def effect():
            started.set()
            if not finish.wait(5):
                raise TimeoutError()
            return 42

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "workflow.db"
            with SQLiteCheckpointStore(path) as a, SQLiteCheckpointStore(path) as b, ThreadPoolExecutor(1) as pool:
                first = pool.submit(context(a).step_once, "effect", effect)
                try:
                    self.assertTrue(started.wait(3))
                    with self.assertRaises(StepUnresolvedError):
                        context(b).step_once("effect", lambda: self.fail("repeated"))
                    self.assertEqual(context(b).step_once("other", lambda: 7), 7)
                finally:
                    finish.set()
                self.assertEqual(first.result(), 42)
                self.assertEqual(context(b).step_once("effect", lambda: self.fail("repeated")), 42)

    def test_unknown_outcome_survives_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "workflow.db"
            with SQLiteCheckpointStore(path) as a:
                with self.assertRaises(TimeoutError):
                    context(a).step_once("write", self._raise_timeout)
            with SQLiteCheckpointStore(path) as b:
                with self.assertRaises(StepUnresolvedError):
                    context(b).step_once("write", lambda: self.fail("uncertain outcome retried"))
                b.save_side_effect("r", "write", None)
                self.assertIsNone(context(b).step_once("write", lambda: self.fail("repeated")))

    @staticmethod
    def _raise_timeout():
        raise TimeoutError()

    def test_file_stores_reopen_with_all_concurrent_runs(self):
        class Model:
            default_model = "offline"

            def chat(self, **kwargs):
                return LLMResponse(content="ok")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shared.db"
            with SQLiteMemoryStore(path) as memory, FlightRecorder(path) as recorder:
                agent = NanoAgent(llm=Model(), tools=ToolRegistry(), memory=memory, recorder=recorder)
                with ThreadPoolExecutor(8) as pool:
                    runs = list(pool.map(agent.run, ["test"] * 128))
            with SQLiteMemoryStore(path) as memory, FlightRecorder(path) as recorder:
                self.assertEqual({r["run_id"] for r in recorder.list_runs(limit=200)},
                                 {r.run_id for r in runs})
                for run in runs:
                    messages = memory.list_messages(run.session_id)
                    self.assertEqual([m["content"] for m in messages], ["test", "ok"])
                with memory._session() as conn:
                    self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_connection_reuse_rollback_and_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in (":memory:", Path(tmp) / "memory.db"):
                with SQLiteMemoryStore(path) as store:
                    with store._session() as first:
                        first.execute("CREATE TABLE probe (id INTEGER PRIMARY KEY)")
                    with self.assertRaises(sqlite3.IntegrityError), store._session() as second:
                        self.assertIs(first, second)
                        second.executemany("INSERT INTO probe VALUES (?)", [(1,), (1,)])
                    with store._session() as conn:
                        self.assertEqual(conn.execute("SELECT count(*) FROM probe").fetchone()[0], 0)
                    with patch("nanoharness._sqlite.os.getpid", return_value=-1):
                        with self.assertRaisesRegex(RuntimeError, "fork"):
                            store.get_session("x")
                store.close()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    store.get_session("x")
