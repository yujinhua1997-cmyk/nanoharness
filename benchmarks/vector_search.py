"""Offline synthetic dense retrieval comparison. Requires the duckdb extra."""
import json
import math
import platform
import random
import statistics
import tempfile
import time
from pathlib import Path

import duckdb
from nanoharness import DuckDBRetrieval, SQLiteMemoryStore


def vector(text: str) -> list[float]:
    rng = random.Random(text)
    return [rng.uniform(-1, 1) for _ in range(64)]


def measure(store, queries):
    hits, times = [], []
    for query in queries:
        start = time.perf_counter()
        rows = store.search_memories(query, limit=5, now_ts=1800000000)
        times.append(1000 * (time.perf_counter() - start))
        hits.append([r["id"] for r in rows])
    return hits, {"p50_ms": round(statistics.median(times), 3),
                  "p95_ms": round(sorted(times)[math.ceil(.95 * len(times))-1], 3)}


def main():
    queries = [f"query{i}" for i in range(30)]
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "source.db"
        with SQLiteMemoryStore(path, embedding_fn=vector, max_vector_scan=10000) as local:
            for i in range(10000):
                local.upsert_memory(mem_key=f"key{i}", mem_value=f"document{i}", created_at=1799000000)
            full, baseline = measure(local, queries)
        with DuckDBRetrieval(Path(root) / "vectors.duckdb") as index:
            start = time.perf_counter()
            with SQLiteMemoryStore(path, embedding_fn=vector, retrieval_backend=index,
                                   retrieval_fallback=False) as accelerated:
                rev = accelerated.sync_retrieval()
                build = time.perf_counter() - start
                fast, indexed = measure(accelerated, queries)
                overlap = sum(len(set(x) & set(y)) for x, y in zip(full, fast))
                if not all(len(row) == 5 for row in full + fast):
                    raise RuntimeError("Missing results")
                print(json.dumps(dict(python=platform.python_version(), duckdb=duckdb.__version__,
                                      documents=10000, revision=rev, dimensions=64, queries=len(queries),
                                      candidate_limit=accelerated.candidate_limit, build_s=round(build, 3),
                                      sqlite_scan=baseline, duckdb_rerank=indexed,
                                      overlap_at_5=round(overlap / (5 * len(queries)), 4),
                                      identical_order=sum(x == y for x, y in zip(full, fast)))))
if __name__ == "__main__":
    main()
