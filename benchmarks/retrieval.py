"""Compare ordered top-5 IDs and scores with a full scan on a fixed mixed-language corpus."""
import json
import time
from statistics import median

from nanoharness import SQLiteMemoryStore

NOW = 1_800_000_000
QUERIES = ("", "项目", "测试", "笔记里", "alpha", "release", "a", "x.y", "foo-bar",
           "里程碑", "文档", "文档 计划", "record42", "record799", "sky", "工作台", "unseen",
           "review", "beta", "note_19", "🚀", "版本管理", "tool", "测试计划", "workspace")


def corpus(store):
    for i in range(800):
        text = ("项目文档 里程碑 alpha", "测试计划 review beta", "工作台 workspace",
                "x.y foo-bar a release", "版本管理 笔记里 sky")[i % 5]
        store.upsert_memory(mem_key=f"note_{i}", mem_value=f"{text} record{i}",
                            created_at=NOW - (i % 7) * 86400,
                            layer=("semantic", "episodic", "procedural")[i % 3])


def scores(store):
    result = []
    for query in QUERIES:
        for layers in (None, ["episodic"], ["procedural", "semantic"]):
            rows = store.search_memories(query, layers=layers, limit=5, now_ts=NOW)
            result.append([(row["id"], row["retrieval_score"]) for row in rows])
    return result


if __name__ == "__main__":
    for fts in (False, True):
        with SQLiteMemoryStore(candidate_limit=800, synonyms={"workspace": ["工作台", "desk"]}) as store:
            store._fts_enabled = fts and store._fts_enabled
            corpus(store)
            store.use_token_index = False
            reference = scores(store)
            store.use_token_index = True
            actual = scores(store)
            if actual != reference:
                raise RuntimeError("Index changed ranked results")
            print(json.dumps({"fts": store._fts_enabled, "groups_matching": len(actual)}))

    with SQLiteMemoryStore() as store:
        start = time.perf_counter()
        for i in range(10000):
            store.upsert_memory(mem_key=f"item{i}", mem_value=f"项目文档 测试 record{i}")
        print(json.dumps({"insert_10000_s": round(time.perf_counter() - start, 3)}))
        for query in ("record42", "项目文档"):
            for indexed in (False, True):
                store.use_token_index = indexed
                timings = []
                for _ in range(12):
                    start = time.perf_counter()
                    store.search_memories(query, limit=5)
                    timings.append(1000 * (time.perf_counter() - start))
                print(json.dumps({"query": query, "indexed": indexed,
                                  "median_ms": round(median(timings), 4)}, ensure_ascii=False))
