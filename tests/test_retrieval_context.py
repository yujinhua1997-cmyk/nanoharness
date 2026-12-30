"""Regression checks for the token index and bounded history pages."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanoharness import LLMResponse, NanoAgent, SQLiteMemoryStore, ScriptedMockLLM, ToolRegistry
from nanoharness.agent import estimate_tokens


class RetrievalTests(unittest.TestCase):
    def test_index_matches_scan_with_fts_layers_aliases_and_long_queries(self):
        with SQLiteMemoryStore(synonyms={"workspace": ["工作台"]}) as store:
            for i, text in enumerate(["今天整理工作台", "测试计划", "x foo-bar", "abc.def", "文档测试"]):
                store.upsert_memory(mem_key=f"note{i}", mem_value=text,
                                    layer="semantic" if i % 2 else "episodic")
            for fts in (store._fts_enabled, False):
                store._fts_enabled = fts
                for query in ("", "测试", "工作台", "workspace", "x", "bar", "abc.def", "note3",
                              " ".join(f"note{i}" for i in range(1100))):
                    for layers in (None, ["episodic"]):
                        store.use_token_index = False
                        want = store.search_memories(query, layers=layers, now_ts=1800000000)
                        store.use_token_index = True
                        got = store.search_memories(query, layers=layers, now_ts=1800000000)
                        self.assertEqual(got, want, (query, layers, fts))

    def test_backfill_and_updates_are_visible_across_connections_without_fts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.db"
            with SQLiteMemoryStore(path) as store:
                store.upsert_memory(mem_key="topic", mem_value="早期文档")
                with store._session() as conn:
                    conn.execute("DROP TABLE memory_tokens")
                    conn.commit()
            with SQLiteMemoryStore(path) as a, SQLiteMemoryStore(path) as b:
                b._fts_enabled = False
                self.assertEqual(b.search_memories("早期")[0]["mem_key"], "topic")
                a.upsert_memory(mem_key="topic", mem_value="当前版本")
                self.assertEqual(b.search_memories("早期"), [])
                self.assertEqual(b.search_memories("当前")[0]["mem_key"], "topic")
                a.upsert_memory(mem_key="theme", mem_value="prefer green palette")
                a.upsert_memory(mem_key="theme", mem_value="avoid green palette")
                self.assertEqual(b.search_memories("prefer"), [])
                with b._session() as conn:
                    self.assertFalse(conn.execute(
                        "SELECT 1 FROM memory_tokens WHERE token IN ('prefer', '早期')"
                    ).fetchone())

    def test_embedding_callback_can_access_store_from_another_thread(self):
        with SQLiteMemoryStore() as store, ThreadPoolExecutor(1) as pool:
            def embed(_):
                pool.submit(store.get_session, "other").result(timeout=2)
                return [1.0, 0.0]

            store.embedding_fn = embed
            store.upsert_memory(mem_key="marker", mem_value="blue")
            self.assertEqual(store.search_memories("unrelated")[0]["mem_key"], "marker")


class ContextTests(unittest.TestCase):
    def test_latest_turn_and_compaction_watermark(self):
        for count in (199, 200, 201, 400, 1000):
            with self.subTest(count=count), SQLiteMemoryStore() as store:
                store.create_session(session_id="s")
                ids = []
                for i in range(count):
                    store.add_message("other", "user", "unrelated")
                    ids.append(store.add_message("s", "user" if i % 2 == 0 else "assistant", f"m{i}"))
                agent = NanoAgent(llm=ScriptedMockLLM([LLMResponse(content="ok")]),
                                  tools=ToolRegistry(), memory=store)
                summary, history = agent._compact_if_needed("s")
                self.assertLessEqual(len(history), 200)
                self.assertEqual([m["id"] for m in history], ids[-len(history):])
                self.assertEqual(history[0]["role"], "user")
                watermark = store.get_session("s")["compacted_before_id"]
                self.assertEqual(watermark, ids[-len(history)-1] if count > 200 else 0)
                self.assertEqual(bool(summary), count > 200)
                self.assertEqual(agent._compact_if_needed("s"), (summary, history))
                agent.run("next", session_id="s")
                self.assertEqual(agent.llm.calls[0]["messages"][-2]["content"], f"m{count-1}")

    def test_concurrent_session_creation_and_monotonic_watermark(self):
        with SQLiteMemoryStore() as store, ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: store.create_session(session_id="s"), range(8)))
            self.assertTrue(all(row["session_id"] == "s" for row in results))
            store.update_session_compaction("s", "new", 200)
            store.update_session_compaction("s", "stale", 100)
            self.assertEqual(store.get_session("s")["summary"], "new")

    def test_long_messages_keep_recent_history_and_anchors(self):
        with SQLiteMemoryStore() as store:
            store.create_session(session_id="s")
            for i in range(220):
                store.add_message("s", "user" if i % 2 == 0 else "assistant",
                                  f"PROJ-2026 message {i} " + "文本" * 100)
            agent = NanoAgent(llm=ScriptedMockLLM([]), memory=store, tools=ToolRegistry(),
                              max_context_tokens=1000)
            summary, history = agent._compact_if_needed("s")
            self.assertIn("PROJ-2026", summary)
            self.assertIn("message 219", history[-1]["content"])
            self.assertGreaterEqual(len(history), 1)
            self.assertLessEqual(estimate_tokens(summary) + sum(
                estimate_tokens(m["content"]) for m in history
            ), 1000)
            self.assertLessEqual(len(summary), 2400)
