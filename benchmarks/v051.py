"""Run one offline comparison round against the version selected by PYTHONPATH."""
import json
import math
import platform
import sqlite3
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nanoharness as nh
from v05 import http_test, wal


def percentiles(samples):
    return dict(n=len(samples), p50_ms=round(statistics.median(samples), 6),
                p95_ms=round(sorted(samples)[math.ceil(.95 * len(samples)) - 1], 6))


def workflow(path, workers):
    with nh.SQLiteCheckpointStore(path) as store:
        wf = nh.DurableWorkflow(store)
        wf.add_node("prepare", lambda state: {"value": state["input"] + 1})
        wf.add_node("effect", lambda state, ctx: {"result": ctx.step_once("emit", lambda: state["value"])})
        start = []
        barrier = threading.Barrier(workers, action=lambda: start.append(time.perf_counter()))

        def run(worker):
            def request(i):
                value = worker * 10000 + i
                result = wf.run({"input": value}, run_id=f"{worker}/{i}")
                if result.status != "completed" or result.state["result"] != value + 1:
                    raise RuntimeError(result.error or "Incorrect workflow result")

            request(-1)
            barrier.wait(timeout=15)
            samples = []
            for i in range(960 // workers):
                before = time.perf_counter()
                request(i)
                samples.append(1000 * (time.perf_counter() - before))
            return samples, time.perf_counter()

        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(run, range(workers)))
        elapsed = max(end for _, end in results) - start[0]
        samples = [t for times, _ in results for t in times]
        return dict(qps=round(len(samples) / elapsed, 1), **percentiles(samples))


def verifier():
    guard = nh.PatternGroundingGuard(name="id", pattern=r"\bID-\d+\b")
    corpus = "ID-1234 " * 25600
    samples = []
    for _ in range(120):
        before = time.perf_counter_ns()
        issues = guard.check("No identifiers here.", corpus)
        samples.append((time.perf_counter_ns() - before) / 1e6)
        if issues:
            raise RuntimeError("Unexpected grounding issue")
    return percentiles(samples)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        print(json.dumps(dict(
            version=nh.__version__, python=platform.python_version(), sqlite=sqlite3.sqlite_version,
            workflow={n: workflow(root / f"wf{n}.db", n) for n in (1, 4, 8, 16)},
            agent={n: wal(root / str(n), n) for n in (4, 8, 16)},
            verifier=verifier(),
            http=http_test({"HTTP_PROXY": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1"}),
        )))
