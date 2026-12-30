"""Pluggable storage for sanitized run records."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import NamedTuple, Protocol, Sequence

from nanoharness._sqlite import SQLiteBase


class RunRow(NamedTuple):
    """Normalized columns shared by recorder adapters, including a redacted JSON tape."""

    run_id: str
    session_id: str
    model_used: str
    status: str
    steps: int
    total_tokens: int
    cache_hit_rate: float
    estimated_cost_usd: float
    grounded: bool
    elapsed_ms: int
    tape_json: str
    created_at: int


class RunBackend(Protocol):
    """Store one tenant's records with atomic batch replacement and read-after-write."""

    def write(self, rows: Sequence[RunRow]) -> None:
        """Commit the whole batch or raise without exposing partial results."""
        ...

    def get(self, run_id: str) -> RunRow | None:
        """Return the latest record for this ID, if present."""
        ...

    def recent(self, limit: int) -> list[RunRow]:
        """Return newest records first, with negative limits meaning all records."""
        ...


_SCHEMA = """
CREATE TABLE IF NOT EXISTS harness_runs (
    run_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, model_used TEXT NOT NULL,
    status TEXT NOT NULL, steps BIGINT NOT NULL, total_tokens BIGINT NOT NULL,
    cache_hit_rate DOUBLE NOT NULL, estimated_cost_usd DOUBLE NOT NULL,
    grounded INTEGER NOT NULL, elapsed_ms BIGINT NOT NULL, tape_json TEXT NOT NULL,
    created_at BIGINT NOT NULL
)
"""
_COLUMNS = ", ".join(RunRow._fields)
_INSERT = f"INSERT OR REPLACE INTO harness_runs ({_COLUMNS}) VALUES "
_VALUES = "(" + ", ".join("?" for _ in RunRow._fields) + ")"
_SINGLE = _INSERT + _VALUES
_GET = f"SELECT {_COLUMNS} FROM harness_runs WHERE run_id = ?"
_RECENT = f"SELECT {_COLUMNS} FROM harness_runs ORDER BY created_at DESC, run_id DESC"


class SQLiteRunBackend(SQLiteBase):
    """Persist run batches in the original SQLite harness_runs table."""

    def __init__(self, db_path: Path | str = ":memory:", *, synchronous: str = "NORMAL") -> None:
        """Open the existing database or initialize a fresh table."""
        super().__init__(db_path, synchronous=synchronous)
        with self._write_session() as conn:
            conn.execute(_SCHEMA)
            conn.commit()

    def write(self, rows: Sequence[RunRow]) -> None:
        """Use one transaction for all rows."""
        if rows:
            with self._write_session() as conn:
                if len(rows) == 1:
                    conn.execute(_SINGLE, rows[0])
                else:
                    conn.executemany(_SINGLE, rows)
                conn.commit()

    def get(self, run_id: str) -> RunRow | None:
        """Fetch a single run by primary key."""
        with self._read_session() as conn:
            row = conn.execute(_GET, (run_id,)).fetchone()
            return RunRow(*row) if row is not None else None

    def recent(self, limit: int) -> list[RunRow]:
        """List recent runs in deterministic order."""
        with self._read_session() as conn:
            return [RunRow(*row) for row in conn.execute(_RECENT + " LIMIT ?", (limit,))]


class DuckDBRunBackend:
    """Optional file-backed DuckDB recorder for a single writer process."""

    def __init__(self, path: Path | str = ":memory:") -> None:
        """Load the optional adapter only when explicitly selected."""
        try:
            import duckdb
        except ImportError as exc:
            raise ImportError("Install nanoharness[duckdb] to use DuckDBRunBackend") from exc
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._db = duckdb.connect(str(path))
        try:
            self._db.execute(_SCHEMA)
        except BaseException:
            self._db.close()
            raise

    def _check_process(self) -> None:
        """Reject an inherited connection before acquiring its lock."""
        if self._pid != os.getpid():
            raise RuntimeError("Open a new DuckDBRunBackend after fork")

    def write(self, rows: Sequence[RunRow]) -> None:
        """Bound statement size while committing all chunks together."""
        self._check_process()
        if not rows:
            return
        unique = list({row.run_id: row for row in rows}.values())
        with self._lock:
            self._db.execute("BEGIN TRANSACTION")
            try:
                for offset in range(0, len(unique), 256):
                    chunk = unique[offset:offset + 256]
                    self._db.execute(_INSERT + ", ".join([_VALUES] * len(chunk)),
                                     [value for row in chunk for value in row])
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def get(self, run_id: str) -> RunRow | None:
        """Fetch one run by ID."""
        self._check_process()
        with self._lock:
            row = self._db.execute(_GET, [run_id]).fetchone()
            return RunRow(*row) if row is not None else None

    def recent(self, limit: int) -> list[RunRow]:
        """Read recent runs under the connection lock."""
        self._check_process()
        with self._lock:
            query = _RECENT if limit < 0 else _RECENT + " LIMIT ?"
            rows = self._db.execute(query, [] if limit < 0 else [limit]).fetchall()
            return [RunRow(*row) for row in rows]

    def close(self) -> None:
        """Release this adapter's database connection."""
        self._check_process()
        with self._lock:
            self._db.close()

    def __enter__(self) -> DuckDBRunBackend:
        """Return this scoped backend."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the owned connection."""
        self.close()
