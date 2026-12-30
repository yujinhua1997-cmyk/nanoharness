"""Atomic batch, backend portability and tenant isolation checks."""
import importlib.util
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

from nanoharness import (DuckDBRunBackend, DurableWorkflow, FlightRecorder, LLMResponse,
                         SQLiteCheckpointStore, SQLiteMemoryStore, SQLiteRunBackend,
                         ScriptedMockLLM, UserWorkspace)


class PersistenceTests(unittest.TestCase):
    def test_messages_one_commit_order_and_rollback(self):
        with SQLiteMemoryStore() as store:
            trace = []
            store._conn.set_trace_callback(trace.append)
            batch = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two", "metadata": {"i": 2}}]
            ids = store.add_messages("a", iter(batch), create_session=True)
            self.assertEqual(trace.count("COMMIT"), 1)
            rows = store.list_messages("a")
            self.assertEqual(ids, [r["id"] for r in rows])
            self.assertEqual(rows[1]["metadata"], {"i": 2})
            with self.assertRaises(sqlite3.IntegrityError):
                store.add_messages("b", [batch[0], {"role": "user", "content": None}], create_session=True)
            self.assertIsNone(store.get_session("b"))
            self.assertEqual(store.list_messages("b"), [])
            self.assertEqual(store.add_messages("c", [], create_session=True), [])
            self.assertIsNone(store.get_session("c"))

    def test_batch_rollback_does_not_mirror_partial_tapes(self):
        with tempfile.TemporaryDirectory() as folder, FlightRecorder(tapes_dir=Path(folder)) as recorder:
            with self.assertRaises(OverflowError):
                recorder.save_runs([{"run_id": "a"}, {"run_id": "b", "steps": 2**100}])
            self.assertEqual(recorder.list_runs(), [])
            self.assertFalse((Path(folder) / "tapes.jsonl").exists())

    def test_custom_backend_receives_sanitized_rows_and_propagates_failure(self):
        backend = Mock()
        marker = "sk-" + "x" * 20
        action = {"signature": "private"}
        with FlightRecorder(backend=backend) as recorder:
            recorder.save_runs([{"run_id": "one", "tape": {"pending_actions": [action], "msg": marker}},
                                {"run_id": "two"}])
            backend.write.assert_called_once()
            rows, = backend.write.call_args.args
            self.assertEqual(len(rows), 2)
            self.assertNotIn(marker, rows[0].tape_json)
            self.assertNotIn("private", rows[0].tape_json)
            self.assertEqual(action["signature"], "private")
            backend.write.side_effect = OSError("offline")
            with self.assertRaises(OSError):
                recorder.save_run({"run_id": "three"})
        backend.close.assert_not_called()
        with self.assertRaises(RuntimeError):
            recorder.get_run("one")

    def check_store(self, factory):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs.db"
            with factory(path) as backend:
                with FlightRecorder(backend=backend) as rec:
                    self.assertEqual(rec.save_runs([]), [])
                    self.assertIsNone(rec.get_run("none"))
                    rec.save_runs([{"run_id": "a", "created_at": 1}, {"run_id": "b", "created_at": 2},
                                   {"run_id": "a", "created_at": 3, "grounded": False}])
                    self.assertFalse(rec.list_runs(limit=1)[0]["grounded"])
                    self.assertEqual(len(rec.list_runs(limit=-1)), 2)
                    with ThreadPoolExecutor(4) as pool:
                        list(pool.map(lambda i: rec.save_run({"run_id": str(i)}), range(12)))
                self.assertEqual(len(backend.recent(20)), 14)
            with factory(path) as backend, FlightRecorder(backend=backend) as rec:
                self.assertEqual(len(rec.list_runs()), 14)
                self.assertFalse(rec.get_run("a")["grounded"])

    def test_sqlite_backend(self):
        self.check_store(SQLiteRunBackend)

    @unittest.skipUnless(importlib.util.find_spec("duckdb"), "optional duckdb extra")
    def test_duckdb_backend(self):
        import duckdb
        self.check_store(DuckDBRunBackend)
        with DuckDBRunBackend() as backend, FlightRecorder(backend=backend) as rec:
            records = [{"run_id": str(i)} for i in range(257)]
            records[-1]["steps"] = 2**70
            with self.assertRaises(duckdb.Error):
                rec.save_runs(records)
            self.assertEqual(rec.list_runs(), [])

    def test_workspace_backend_per_principal(self):
        def factory(directory):
            return SQLiteRunBackend(directory / "custom.db")

        with tempfile.TemporaryDirectory() as folder:
            for principal in ("alice", "bob"):
                llm = ScriptedMockLLM([LLMResponse(content="ok")])
                with UserWorkspace(folder, principal, llm=llm, run_backend_factory=factory) as workspace:
                    run = workspace.agent.run(principal)
                    self.assertEqual([r["run_id"] for r in workspace.recorder.list_runs()], [run.run_id])
                    self.assertFalse((workspace.directory / "runs.db").exists())
                    self.assertEqual([m["role"] for m in workspace.memory.list_messages(run.session_id)],
                                     ["user", "assistant"])
                with self.assertRaises(RuntimeError):
                    workspace.recorder.backend.get(run.run_id)

    def test_checkpoint_adapter_is_not_replaced_when_empty(self):
        class Adapter:
            def __bool__(self):
                return False

        with SQLiteCheckpointStore() as store:
            adapter = Adapter()
            for name in ("load", "save", "claim_step", "save_side_effect"):
                setattr(adapter, name, getattr(store, name))
            workflow = DurableWorkflow(adapter)
            workflow.add_node("first", lambda state, ctx: {"x": ctx.step_once("test", lambda: 42)})
            self.assertEqual(workflow.run(run_id="job").state["x"], 42)
            self.assertEqual(store.load("job").status, "completed")
