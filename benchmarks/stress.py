"""Offline closed-loop load test. Run with PYTHONPATH=src python3 benchmarks/stress.py."""
import json
import math
import os
import platform
import resource
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanoharness import (FlightRecorder, LLMResponse, NanoAgent, SQLiteMemoryStore,
                         ToolCall, ToolExecutor, ToolRegistry, ToolRiskTier)


def run(case, concurrency, count, folder):
    tools = ToolRegistry()
    fanout = {"single": 1, "inline": 1, "fanout": 4, "serial": 4}.get(case, 0)
    if fanout:
        @tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
        def lookup(index: int):
            if fanout == 4:
                time.sleep(.01)
            return {"value": "done"}

    class Model:
        default_model = "offline"

        def chat(self, messages, **kwargs):
            if fanout and messages[-1]["role"] == "user":
                return LLMResponse(tool_calls=[
                    ToolCall(id=str(i), name="lookup", arguments={"index": i})
                    for i in range(fanout)])
            return LLMResponse(content="ok")

    memory = recorder = None
    if case in ("ram", "disk"):
        memory = SQLiteMemoryStore(folder / "memory.db" if case == "disk" else ":memory:")
        recorder = FlightRecorder(folder / "runs.db" if case == "disk" else ":memory:")
    if case.startswith("search"):
        memory = SQLiteMemoryStore()
        for i in range(int(case[6:])):
            memory.upsert_memory(mem_key=f"item{i}", mem_value=f"项目文档 测试 record{i}")
    workers = int(os.environ.get("NANOHARNESS_BENCH_WORKERS", 0))
    executor = ToolExecutor(workers) if workers else None
    agent = NanoAgent(tool_executor=executor, llm=Model(), tools=tools, memory=memory, recorder=recorder,
                      parallel_tool_workers=1 if case == "serial" else 4,
                      tool_timeout_seconds=None if case == "inline" else 30)

    def request():
        if case.startswith("search"):
            hits = memory.search_memories("record42", limit=5)
            return "ok" if hits and hits[0]["mem_key"] == "item42" else "miss"
        result = agent.run("hello")
        if result.status != "completed" or result.reply != "ok":
            return "bad_result_" + result.status
        if len(result.tool_traces) != fanout or any(
                "done" not in t.get("result_preview", "") for t in result.tool_traces):
            return "bad_tool"
        return "ok"

    gate = threading.Barrier(concurrency + 1)
    def worker():
        gate.wait()
        samples = []
        for _ in range(count // concurrency):
            start = time.perf_counter()
            try:
                outcome = request()
            except Exception as exc:
                outcome = type(exc).__name__
            samples.append(((time.perf_counter() - start) * 1000, outcome))
        return samples

    for _ in range(5):
        if request() != "ok":
            raise RuntimeError("warmup failed")
    with ThreadPoolExecutor(concurrency) as pool:
        futures = [pool.submit(worker) for _ in range(concurrency)]
        cpu, start = time.process_time(), time.perf_counter()
        gate.wait()
        samples = [s for f in futures for s in f.result()]
        elapsed, cpu = time.perf_counter() - start, time.process_time() - cpu
    times = sorted(t for t, _ in samples)
    outcomes = Counter(o for _, o in samples)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(case=case, concurrency=concurrency, pool_workers=workers or agent.parallel_tool_workers, n=len(times), outcomes=outcomes,
                          seconds=round(elapsed, 4), goodput=round(outcomes["ok"]/elapsed, 2),
                          cpu_cores=round(cpu/elapsed, 2),
                          peak_mib=round(rss/(1048576 if sys.platform == "darwin" else 1024), 2),
                          **{f"p{p}_ms": round(times[math.ceil(len(times)*p/100)-1], 4)
                             for p in (50, 95, 99)})))
    agent.close()
    if executor:
        executor.close()
    for store in (memory, recorder):
        if store is not None:
            store.close()


if __name__ == "__main__":
    if len(sys.argv) == 4:
        with tempfile.TemporaryDirectory() as tmp:
            run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(tmp))
    else:
        print(json.dumps(dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                              platform=platform.platform())), flush=True)
        for name, n in dict(empty=32000, single=3200, inline=3200, ram=3200, disk=640,
                            fanout=320, serial=320, search100=640, search1000=320,
                            search10000=96).items():
            levels = (1, 8) if name.startswith("search") else (1, 8, 32)
            for c in levels:
                subprocess.run([sys.executable, __file__, name, str(c), str(n)], check=True)
