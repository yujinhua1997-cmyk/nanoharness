"""Measure synchronous file writes and the existing offline Agent workload."""
import json
import platform
import sqlite3
import tempfile
import time
from pathlib import Path

import nanoharness as nh
from v05 import wal


def measure(items, single, batch, width):
    start = time.perf_counter()
    if width == 1:
        for item in items:
            single(item)
    else:
        for i in range(0, len(items), width):
            batch(items[i:i + width])
    return round(len(items) / (time.perf_counter() - start), 1)


def imports(root, width):
    messages = [{"role": "user", "content": f"item {i}", "metadata": {"i": i}} for i in range(4096)]
    runs = [{"run_id": str(i), "tape": {"user_message": m["content"]}} for i, m in enumerate(messages)]
    with nh.SQLiteMemoryStore(root / "memory.db") as mem, nh.FlightRecorder(root / "runs.db") as rec:
        mem.create_session(session_id="test")
        msg_rate = measure(messages, lambda m: mem.add_message("test", **m),
                           lambda batch: mem.add_messages("test", batch), width)
        run_rate = measure(runs, rec.save_run, lambda batch: rec.save_runs(batch), width)
        stored = mem.list_messages("test", limit=len(messages))
        if [m["metadata"] for m in stored] != [m["metadata"] for m in messages]:
            raise RuntimeError("Incorrect message order or metadata")
        if {r["run_id"]: r["tape"] for r in rec.list_runs(limit=-1)} != {r["run_id"]: r["tape"] for r in runs}:
            raise RuntimeError("Incorrect trajectory data")
        return dict(messages_per_sec=msg_rate, runs_per_sec=run_rate)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        widths = [1, 64] if hasattr(nh.FlightRecorder, "save_runs") else [1]
        print(json.dumps(dict(version=nh.__version__, python=platform.python_version(),
                              sqlite=sqlite3.sqlite_version,
                              imports={w: imports(root / f"bulk{w}", w) for w in widths},
                              agent={w: wal(root / str(w), w) for w in (4, 8, 16)})))
