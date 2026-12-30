"""Shared writer locks, recorder fast path, mirror integrity and OTLP lifecycle."""
import gc
import json
import os
import tempfile
import threading
import time
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from nanoharness import (FlightRecorder, LLMResponse, NanoAgent, ScriptedMockLLM,
                         SQLiteCheckpointStore, SQLiteMemoryStore, ToolCall, ToolRegistry, ToolRiskTier)
from nanoharness._sqlite import _file_locks


@contextmanager
def collector():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.server.accepts += 1

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.received.append(body["resourceSpans"])
            self.server.arrived.set()
            self.server.gate.wait(3)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, patch.dict(
        os.environ, {"HTTP_PROXY": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1"}, clear=True
    ):
        server.accepts = 0
        server.received = []
        server.arrived = threading.Event()
        server.gate = threading.Event()
        server.gate.set()
        server.endpoint = f"http://127.0.0.1:{server.server_port}/v1/traces"
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            yield server
        finally:
            server.gate.set()
            server.shutdown()
            thread.join()


class PolishTests(unittest.TestCase):
    def test_sqlite_same_file_multi_store_shared_write_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "app.db"
            alias = Path(folder) / "alias.db"
            alias.symlink_to(path)
            with SQLiteMemoryStore(path) as memory, FlightRecorder(alias) as rec, SQLiteCheckpointStore(path) as ck:
                owner = weakref.ref(memory._lock_ref)
                self.assertIs(memory._lock, rec.backend._lock)
                self.assertIs(memory._lock, ck._lock)
                with memory._write_session(), ck._write_session():
                    rec.save_run({"run_id": "nested"})
                barrier = threading.Barrier(8, timeout=5)

                def write(i):
                    barrier.wait()
                    for j in range(32):
                        key = f"{i}-{j}"
                        memory.add_message("batch", "user", key)
                        rec.save_run({"run_id": key})
                        ck.save_side_effect("run", key, key)

                with ThreadPoolExecutor(8) as pool:
                    list(pool.map(write, range(8)))
                self.assertEqual(len(memory.list_messages("batch", limit=300)), 256)
                self.assertEqual(len(rec.list_runs(limit=-1)), 257)
                self.assertEqual(len(ck.list_side_effects("run")), 256)
            gc.collect()
            self.assertIsNone(owner())
            self.assertNotIn((os.getpid(), os.path.realpath(path)), _file_locks)
            with SQLiteMemoryStore() as a, SQLiteMemoryStore() as b:
                self.assertIsNot(a._lock, b._lock)

    def test_flight_recorder_mirror_thread_safe_large_lines(self):
        secret = "sk-" + "z" * 24
        payload = "x" * 16384 + "\n字段"
        with tempfile.TemporaryDirectory() as folder, FlightRecorder(tapes_dir=Path(folder)) as rec:
            def write(i):
                row = {"run_id": str(i), "tape": {"content": payload, "secret": secret,
                                                  "pending_actions": [{"signature": "private"}]}}
                if i % 2:
                    rec.save_run(row, return_clean=False)
                else:
                    rec.save_runs([row])

            with ThreadPoolExecutor(8) as pool:
                list(pool.map(write, range(128)))
            lines = (Path(folder) / "tapes.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 128)
            ids = set()
            for line in lines:
                self.assertNotIn(secret, line)
                self.assertNotIn("private", line)
                row = json.loads(line)
                ids.add(row["run_id"])
                self.assertEqual(row["tape"]["content"], payload)
            self.assertEqual(ids, set(map(str, range(128))))

    def test_flight_recorder_otlp_keep_alive_and_background_dispatch(self):
        with collector() as server:
            with FlightRecorder() as rec:
                self.assertIsNone(rec._transport)
                rec.save_run({"run_id": "test"})
                for _ in range(5):
                    result = rec.push_otel_otlp("test", endpoint=server.endpoint)
                    self.assertEqual(result, {"ok": True, "status_code": 200, "spans_sent": 1})
                self.assertEqual(server.accepts, 1)
                self.assertIsNone(rec._transport.worker)
                server.arrived.clear()
                server.gate.clear()
                try:
                    result = rec.push_otel_otlp("test", endpoint=server.endpoint, background=True)
                    self.assertEqual(result, {"ok": True, "queued": True, "spans_sent": 1})
                    self.assertTrue(server.arrived.wait(2))
                    self.assertFalse(server.gate.is_set())
                    self.assertEqual(server.accepts, 1)
                finally:
                    server.gate.set()
            self.assertEqual(len(server.received), 6)
            self.assertFalse(rec._transport.worker.is_alive())
            self.assertEqual(rec._transport.pool._live, 0)

    def test_otlp_queue_full_and_gc_cleanup(self):
        with collector() as server:
            rec = FlightRecorder()
            rec.save_run({"run_id": "test"})
            options = {"endpoint": server.endpoint, "background": True}
            server.gate.clear()
            try:
                self.assertTrue(rec.push_otel_otlp("test", **options)["queued"])
                self.assertTrue(server.arrived.wait(2))
                transport = rec._transport
                for _ in range(64):
                    self.assertTrue(rec.push_otel_otlp("test", **options)["queued"])
                self.assertEqual(rec.push_otel_otlp("test", **options),
                                 {"ok": False, "dropped": True, "error": "OTLP background queue full"})
            finally:
                server.gate.set()
            ref = weakref.ref(rec)
            del rec
            gc.collect()
            self.assertIsNone(ref())
            self.assertFalse(transport.worker.is_alive())
            self.assertTrue(transport.pool._closed)
            self.assertEqual(transport.pool._live, 0)

    def test_flight_recorder_return_clean_false_skips_extra_parse(self):
        secret = "sk-" + "z" * 24
        record = {"run_id": "test", "tape": {"final_reply": secret}}
        with FlightRecorder() as rec:
            with patch("nanoharness.harness.recorder.json.loads", side_effect=AssertionError("extra parse")):
                self.assertIsNone(rec.save_run(record, return_clean=False))
            self.assertNotIn(secret, str(rec.get_run("test")))
            self.assertEqual(rec.save_run(record)["tape"], rec.get_run("test")["tape"])
            self.assertEqual(record["tape"]["final_reply"], secret)
            with patch.object(rec, "save_run", wraps=rec.save_run) as save, NanoAgent(
                llm=ScriptedMockLLM([LLMResponse(content="ok")]), tools=ToolRegistry(), recorder=rec
            ) as agent:
                result = agent.run("hello")
                self.assertIs(save.call_args.kwargs["return_clean"], False)
                self.assertEqual(rec.get_run(result.run_id)["tape"]["final_reply"], "ok")
                self.assertTrue(rec.replay_run(result.run_id)["policy_compliant"])

    def test_otel_tool_spans_capture_real_timestamps_and_duration(self):
        tools = ToolRegistry()

        @tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
        def timed_lookup() -> dict:
            time.sleep(0.025)
            return {"ok": True}

        llm = ScriptedMockLLM(
            [
                LLMResponse(tool_calls=[ToolCall(id="t1", name="timed_lookup", arguments={})]),
                LLMResponse(content="Done."),
            ]
        )
        with FlightRecorder(":memory:") as rec, NanoAgent(llm=llm, tools=tools, recorder=rec) as agent:
            res = agent.run("run timed tool")
            self.assertGreaterEqual(res.tool_traces[0]["duration_ms"], 20.0)
            spans = rec.export_otel_spans(res.run_id)["spans"]
            tool_span = spans[1]
            span_ms = (tool_span["end_time_unix_nano"] - tool_span["start_time_unix_nano"]) / 1_000_000.0
            self.assertGreaterEqual(span_ms, 20.0)
