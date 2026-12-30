"""Compare shared-file WAL, OTLP connection reuse and concurrent JSONL integrity."""
import json
import math
import os
import platform
import sqlite3
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import nanoharness as nh
from v05 import Model


def shared_file(path, workers):
    tools = nh.ToolRegistry()
    tools.register(lambda: "ready", name="lookup")
    with nh.SQLiteMemoryStore(path) as memory, nh.FlightRecorder(path) as recorder, nh.NanoAgent(
        llm=Model(), tools=tools, memory=memory, recorder=recorder
    ) as agent:
        starts = []
        barrier = threading.Barrier(workers, action=lambda: starts.append(time.perf_counter()))

        def run():
            agent.run("warmup")
            barrier.wait(timeout=15)
            latencies = []
            for _ in range(960 // workers):
                start = time.perf_counter()
                result = agent.run("test")
                latencies.append((time.perf_counter() - start) * 1000)
                if result.status != "completed" or "ready" not in result.tool_traces[0]["result_preview"]:
                    raise RuntimeError("Unexpected agent result")
            return time.perf_counter(), latencies

        with ThreadPoolExecutor(workers) as pool:
            jobs = [pool.submit(run) for _ in range(workers)]
            results = [job.result() for job in jobs]
        seconds = max(end for end, _ in results) - starts[0]
        samples = sorted(ms for _, times in results for ms in times)
        if len(recorder.list_runs(limit=-1)) != len(samples) + workers:
            raise RuntimeError("Missing run")
        return dict(n=len(samples), qps=round(len(samples) / seconds, 1),
                    p50_ms=round(statistics.median(samples), 3),
                    p95_ms=round(samples[math.ceil(.95 * len(samples)) - 1], 3))


def otlp():
    class Collector(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.server.accepts += 1

        def log_message(self, *args):
            pass

        def do_POST(self):
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))["resourceSpans"]
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as server, patch.dict(
        os.environ, {"NO_PROXY": "127.0.0.1"}, clear=True
    ):
        server.accepts = 0
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            with nh.FlightRecorder() as recorder:
                recorder.save_run({"run_id": "one"})
                for _ in range(5):
                    response = recorder.push_otel_otlp("one", endpoint=f"http://127.0.0.1:{server.server_port}/v1/traces")
                    if not response["ok"]:
                        raise RuntimeError(response)
            return dict(requests=5, tcp_accepts=server.accepts)
        finally:
            server.shutdown()
            thread.join()


def mirror(root):
    payload = "x" * 16384
    marker = "sk-" + "a" * 24
    with nh.FlightRecorder(tapes_dir=root) as recorder, ThreadPoolExecutor(8) as pool:
        def write(i):
            recorder.save_run({"run_id": str(i), "tape": {"text": payload, "token": marker}})
        list(pool.map(write, range(256)))
    lines = (root / "tapes.jsonl").read_text().splitlines()
    valid = set()
    for line in lines:
        try:
            record = json.loads(line)
            if record["tape"]["text"] == payload and marker not in line:
                valid.add(record["run_id"])
        except (ValueError, KeyError, TypeError):
            continue
    return dict(lines=len(lines), intact=len(valid.intersection(map(str, range(256)))))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        print(json.dumps(dict(version=nh.__version__, python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                              wal={n: shared_file(root / f"{n}.db", n) for n in (4, 8, 16)},
                              otlp=otlp(), mirror=mirror(root))))
