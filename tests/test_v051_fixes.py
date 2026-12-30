"""Regression tests for the 0.5.1 storage, executor, HTTP and verifier fixes."""
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from nanoharness import (DurableWorkflow, FlightRecorder, LLMResponse, NanoAgent,
                         OpenAICompatibleClient, ScriptedMockLLM, ToolCall, ToolRegistry,
                         PatternGroundingGuard, SQLiteCheckpointStore, SQLiteMemoryStore,
                         ToolExecutor)
from nanoharness._sqlite import SQLiteBase
from nanoharness.execution import ToolFailure


@contextmanager
def endpoint():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.server.connections += 1

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.payloads.append(body)
            data = (b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
                    if body.get("stream") else b'{"choices":[{"message":{"content":"ok"}}]}')
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.connections = 0
        server.payloads = []
        server.url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class Fixes(unittest.TestCase):
    def test_sqlite_synchronous_default_normal_and_configurable_full(self):
        def level(store):
            with store._read_session() as conn:
                return conn.execute("PRAGMA synchronous").fetchone()[0]

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            for cls in (SQLiteBase, SQLiteMemoryStore, FlightRecorder, SQLiteCheckpointStore):
                path = Path(tmp) / f"{cls.__name__}.db"
                for options, expected in [({}, 1), ({"synchronous": "FULL"}, 2), ({"synchronous": "off"}, 0)]:
                    with cls(path, **options) as store:
                        self.assertEqual(level(store), expected)
                        self.assertEqual(pool.submit(level, store).result(), expected)
                with self.assertRaises(ValueError):
                    cls(path, synchronous="EXTRA")

    def test_workflow_skips_empty_checkpoint_and_refreshes_on_recovery(self):
        with SQLiteCheckpointStore() as store:
            saves = []
            save = store.save

            def capture(run):
                saves.append(run.status)
                save(run)

            wf = DurableWorkflow(store).add_node("divide", lambda s: {"value": 1 / s["n"]})
            with patch.object(store, "save", capture):
                wf.run({"n": 0}, run_id="resume")
                wf.run({"n": 1}, run_id="resume")
                wf.run({"n": 2}, run_id="fresh")
            self.assertEqual(saves, ["failed", "running", "completed", "completed"])
            self.assertEqual(store.load("fresh").state["value"], .5)

    def test_tool_executor_cancels_queued_futures_on_timeout_and_isolates_exceptions(self):
        gate = threading.Event()
        calls = []
        futures = []

        def blocked(i):
            calls.append(i)
            gate.wait(2)

        def mixed(i):
            if not i:
                raise RuntimeError("unexpected")
            return i

        with ToolExecutor(max_workers=1, max_queue=2) as pool:
            submit = pool._submit

            def track(*args):
                future = submit(*args)
                futures.append(future)
                return future

            try:
                with patch.object(pool, "_submit", track):
                    results = pool.run(blocked, [1, 2, 3], .08)
                self.assertEqual([r.code for r in results], ["execution_timeout", "queue_timeout", "queue_timeout"])
                self.assertEqual([f.cancelled() for f in futures], [False, True, True])
                self.assertEqual(pool.inflight, 1)
            finally:
                gate.set()
        self.assertEqual(calls, [1])
        self.assertEqual(pool.inflight, 0)
        with ToolExecutor(max_workers=2) as pool:
            error, success = pool.run(mixed, [0, 42], 1)
            self.assertEqual(error, ToolFailure("execution_error", "Tool execution raised unexpected error: unexpected"))
            self.assertEqual(success, 42)

    def test_agent_clears_thread_local_after_unexpected_tool_failure(self):
        tools = ToolRegistry()
        tools.register(lambda: "ok", name="read")
        model = ScriptedMockLLM([
            LLMResponse(tool_calls=[ToolCall(id="a", name="read", arguments={})]),
            LLMResponse(content="done"),
        ])
        with ToolExecutor(1) as pool, NanoAgent(
            llm=model, tools=tools, tool_executor=pool, tool_timeout_seconds=2
        ) as agent:
            with patch.object(tools, "execute", side_effect=RuntimeError("unexpected")):
                result = agent.run("read")
            self.assertEqual(result.tool_traces[0]["execution_error"], "execution_error")
            self.assertEqual(pool.run(lambda _: hasattr(agent._subagent_results_local, "records"), [0], 1), [False])

    def test_keep_alive_pool_respects_no_proxy_and_multi_origin_buckets(self):
        env = {"HTTP_PROXY": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1"}
        with patch.dict(os.environ, env, clear=True), endpoint() as a, endpoint() as b, endpoint() as c:
            with OpenAICompatibleClient(api_key="test", pool_size=2, max_retries=0) as client:
                for server in (a, b, a, b):
                    client.base_url = server.url
                    self.assertEqual(client.chat(messages=[]).content, "ok")
                self.assertEqual((a.connections, b.connections), (1, 1))
                for server in (c, b, a):
                    client.base_url = server.url
                    client.chat(messages=[])
                self.assertEqual((a.connections, b.connections, c.connections), (2, 1, 1))
            self.assertFalse(client._pool._idle)
            self.assertEqual(client._pool._live, 0)

    def test_chat_stream_omits_temperature_for_reasoning_models(self):
        with patch.dict(os.environ, {}, clear=True), endpoint() as server, OpenAICompatibleClient(
            api_key="test", base_url=server.url, max_retries=0
        ) as client:
            for model in ("o3-mini", "O1", "o4-mini", "ordinary"):
                client.chat(messages=[], model=model)
                self.assertEqual(list(client.chat_stream(messages=[], model=model)), ["ok"])
                chat, stream = server.payloads[-2:]
                self.assertEqual(stream, dict(chat, stream=True))
                self.assertEqual("temperature" in stream, model == "ordinary")

    def test_pattern_grounding_guard_early_exit_skips_large_corpus_scan(self):
        class Untouched(str):
            def strip(self):
                raise AssertionError("Unexpected corpus access")

        guard = PatternGroundingGuard(name="id", pattern=r"\bID-\d+\b", ignore_values={"ID-0"})
        corpus = Untouched("ID-1234 " * 25600)
        with patch.object(guard, "_pattern", wraps=guard._pattern) as pattern:
            self.assertEqual(guard.check("ignore ID-0", corpus), [])
            pattern.finditer.assert_called_once_with("ignore ID-0")
        start = time.perf_counter()
        for _ in range(100):
            self.assertEqual(guard.check("no identifiers", corpus), [])
        self.assertLess((time.perf_counter() - start) / 100, .0001)
        issues = guard.check("ID-123 id-123 ID-1234", str(corpus))
        self.assertEqual([issue.entity for issue in issues], ["ID-123"])
