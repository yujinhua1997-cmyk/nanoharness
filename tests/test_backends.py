"""Isolation, synchronization, fallback and optional real database integration."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from nanoharness import (DuckDBRetrieval, LLMResponse, ScriptedMockLLM, SQLiteMemoryStore,
                         ToolCall, ToolRiskTier, UserWorkspace)


class Index:
    def __init__(self):
        self.versions = {}
        self.changes = []
        self.queries = []
        self.ids = []

    def revision(self, namespace):
        return self.versions.get(namespace, 0)

    def apply(self, namespace, previous, revision, changes):
        assert self.revision(namespace) == previous
        self.changes.extend(changes)
        self.versions[namespace] = revision

    def search(self, query):
        self.queries.append(query)
        return self.ids


def embed(text):
    return [1.0, 0.0] if "blue" in text or "ocean" in text else [0.0, 1.0]


class BackendTests(unittest.TestCase):
    def test_incremental_changes_from_unindexed_writer_and_layer_filter(self):
        index = Index()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.db"
            with SQLiteMemoryStore(path) as writer:
                writer.upsert_memory(mem_key="color", mem_value="prefer red")
                with SQLiteMemoryStore(path, retrieval_backend=index, retrieval_mode="all", candidate_limit=128,
                                       retrieval_fallback=False) as reader:
                    reader.sync_retrieval()
                    reader.sync_retrieval()
                    self.assertEqual(len(index.changes), 1)
                    writer.upsert_memory(mem_key="color", mem_value="avoid red")
                    writer.upsert_memory(mem_key="note", mem_value="red", layer="episodic")
                    reader._fts_enabled = False
                    index.ids = [1, 2, 2, 3, 9000]
                    hits = reader.search_memories("red", layers=["semantic"])
                    self.assertEqual([r["mem_value"] for r in hits], ["avoid red"])
                    self.assertIn((1, ""), [(c.memory_id, c.layer) for c in index.changes])
                    self.assertEqual(index.queries[0].layers, ("semantic",))
                    self.assertEqual(index.queries[0].limit, 128)

    def test_invalid_candidates_and_outage_fallback(self):
        index = Index()
        with SQLiteMemoryStore(embedding_fn=embed, retrieval_backend=index) as mem:
            mem.upsert_memory(mem_key="color", mem_value="blue")
            index.ids = ["not an ID"]
            with self.assertLogs("nanoharness.memory", "WARNING"):
                self.assertEqual(mem.search_memories("ocean")[0]["mem_value"], "blue")
            mem.retrieval_fallback = False
            with self.assertRaises(ValueError):
                mem.search_memories("ocean")
            def offline(query):
                raise ConnectionError("offline")
            index.search = offline
            with self.assertRaises(ConnectionError):
                mem.search_memories("ocean")
            mem.retrieval_fallback = True
            with self.assertLogs("nanoharness.memory", "WARNING"):
                self.assertEqual(len(mem.search_memories("ocean")), 1)

    def test_changed_source_discards_stale_candidates(self):
        index = Index()
        with SQLiteMemoryStore(embedding_fn=embed, retrieval_backend=index) as mem:
            mem.upsert_memory(mem_key="first", mem_value="red")
            def stale(query):
                mem.upsert_memory(mem_key="second", mem_value="blue")
                return [1]
            index.search = stale
            self.assertEqual(mem.search_memories("ocean")[0]["mem_key"], "second")

    def test_user_boundaries_and_approval_restart(self):
        def model():
            return ScriptedMockLLM([LLMResponse(tool_calls=[
                ToolCall(id="c", name="confirm", arguments={})]), LLMResponse(content="ok")])

        with tempfile.TemporaryDirectory() as tmp:
            index = Index()
            opts = dict(approval_secret="same-test-secret", retrieval_backend=index,
                        retrieval_mode="all", retrieval_fallback=False)
            with UserWorkspace(tmp, "../alice", llm=model(), **opts) as a, \
                    UserWorkspace(tmp, "bob", llm=model(), **opts) as b:
                self.assertEqual(a.directory.parent, Path(tmp).resolve())
                self.assertNotEqual(a.directory, b.directory)
                for user in (a, b):
                    user.tools.register(lambda: True, name="confirm", tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
                a.tools.execute("save_memory", {"mem_key": "choice", "mem_value": "blue"})
                b.tools.execute("save_memory", {"mem_key": "choice", "mem_value": "red"})
                index.ids = [1]
                first = a.agent.run("choice", session_id="same")
                b.agent.run("choice", session_id="same")
                self.assertEqual(len(index.versions), 2)
                self.assertEqual(len(b.memory.list_messages("same")), 2)
                self.assertNotIn("blue", str(b.agent.llm.calls))
                self.assertIn("red", str(b.agent.llm.calls))
                self.assertIsNone(b.recorder.get_run(first.run_id))
                a.checkpoints.save_side_effect("same", "k", 123)
                self.assertEqual(b.checkpoints.get_side_effect("same", "k"), (False, None))
                prop, = first.pending_actions
                self.assertFalse(b.agent.execute_confirmed_action(prop)["executed"])
                self.assertNotEqual(a.hooks.artifacts_dir, b.hooks.artifacts_dir)
            with UserWorkspace(tmp, "../alice", llm=model(), **opts) as a:
                a.tools.register(lambda: True, name="confirm", tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
                self.assertTrue(a.agent.execute_confirmed_action(prop)["executed"])
                self.assertFalse(a.agent.execute_confirmed_action(prop)["executed"])

    @unittest.skipUnless(importlib.util.find_spec("duckdb"), "optional duckdb extra")
    def test_duckdb_dense_lexical_update_and_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.db"
            target = Path(tmp) / "index.duckdb"
            opts = dict(embedding_fn=embed, retrieval_fallback=False)
            with DuckDBRetrieval(target) as db, SQLiteMemoryStore(
                source, retrieval_backend=db, **opts
            ) as mem:
                mem.upsert_memory(mem_key="one", mem_value="blue")
                mem.upsert_memory(mem_key="two", mem_value="red")
                self.assertEqual([r["mem_key"] for r in mem.search_memories("ocean")], ["one"])
                self.assertEqual(mem.search_memories("ocean", layers=["procedural"]), [])
                with SQLiteMemoryStore(retrieval_backend=db, **opts) as other:
                    other.upsert_memory(mem_key="one", mem_value="red")
                    self.assertFalse(other.search_memories("ocean"))
            with DuckDBRetrieval(target) as db, SQLiteMemoryStore(
                source, retrieval_backend=db, **opts
            ) as mem:
                self.assertEqual(mem.sync_retrieval(), 2)
                mem.upsert_memory(mem_key="one", mem_value="red")
                self.assertFalse(mem.search_memories("ocean"))
                mem.embedding_fn = None
                mem.retrieval_mode = "all"
                mem._fts_enabled = False
                self.assertEqual(len(mem.search_memories("red")), 2)
