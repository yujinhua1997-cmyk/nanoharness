"""Optional candidate databases. SQLite remains authoritative for memory payloads."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence


@dataclass(frozen=True)
class IndexChange:
    """An empty layer is a tombstone. Replaying the same change must be safe."""
    memory_id: int
    layer: str
    tokens: tuple[str, ...] = ()
    vector: tuple[float, ...] = ()


@dataclass(frozen=True)
class RetrievalQuery:
    """Specify a revision, layers and a bounded candidate request."""
    namespace: str
    revision: int
    tokens: tuple[str, ...]
    vector: tuple[float, ...]
    layers: tuple[str, ...]
    limit: int


class RetrievalBackend(Protocol):
    """Implement with a SQL, vector or search database. Never mix namespaces."""

    def revision(self, namespace: str) -> int:
        """Return the last committed source revision, or zero for a new index."""
        ...

    def apply(self, namespace: str, previous: int, revision: int, changes: Sequence[IndexChange]) -> None:
        """Atomically apply a batch only if the stored revision equals previous."""
        ...

    def search(self, query: RetrievalQuery) -> Sequence[int]:
        """Return ranked IDs for this namespace and revision, or raise on stale data."""
        ...


class DuckDBRetrieval:
    """Optional DuckDB candidate index with vectorized exact cosine and token overlap."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        """Open the optional DuckDB database and initialize its tables."""
        try:
            import duckdb
        except ImportError as exc:
            raise ImportError("Install nanoharness[duckdb] to use DuckDBRetrieval") from exc
        self._lock = threading.RLock()
        self._db = duckdb.connect(str(path))
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS nh_revisions (
                scope VARCHAR PRIMARY KEY, rev BIGINT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS nh_candidates (
                scope VARCHAR, mid BIGINT, layer VARCHAR, tokens VARCHAR[], vec FLOAT[],
                PRIMARY KEY (scope, mid)
            )
        """)

    def revision(self, namespace: str) -> int:
        """Read the last indexed source revision for this namespace."""
        with self._lock:
            row = self._db.execute("SELECT rev FROM nh_revisions WHERE scope=?", [namespace]).fetchone()
            return row[0] if row else 0

    def apply(self, namespace: str, previous: int, revision: int, changes: Sequence[IndexChange]) -> None:
        """Replace candidates and advance the revision in a single transaction."""
        with self._lock:
            self._db.execute("BEGIN TRANSACTION")
            try:
                if previous != self.revision(namespace) or revision <= previous:
                    raise RuntimeError("Index revision changed during synchronization")
                ids = [c.memory_id for c in changes]
                self._db.execute(
                    "DELETE FROM nh_candidates WHERE scope=? AND mid IN (SELECT unnest(?::BIGINT[]))",
                    [namespace, ids],
                )
                live = [c for c in changes if c.layer]
                if live:
                    self._db.execute("""
                        INSERT INTO nh_candidates
                        SELECT ?, unnest(?::BIGINT[]), unnest(?::VARCHAR[]),
                               unnest(?::VARCHAR[][]), unnest(?::FLOAT[][])
                    """, [namespace, [c.memory_id for c in live], [c.layer for c in live],
                          [list(c.tokens) for c in live], [list(c.vector) for c in live]])
                self._db.execute("INSERT OR REPLACE INTO nh_revisions VALUES (?, ?)", [namespace, revision])
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def search(self, query: RetrievalQuery) -> list[int]:
        """Rank candidates by dense or lexical similarity inside the requested namespace."""
        with self._lock:
            if self.revision(query.namespace) != query.revision:
                raise RuntimeError("Index revision changed before search")
            rows = self._db.execute("""
                WITH q AS (SELECT ?::VARCHAR[] AS terms, ?::FLOAT[] AS v),
                scores AS (
                    SELECT mid,
                        len(list_intersect(tokens, terms)) /
                          sqrt(greatest(1, len(tokens) * len(terms))) AS lexical,
                        CASE WHEN len(v)>0 AND len(vec)=len(v)
                             THEN list_cosine_similarity(vec, v) ELSE 0 END AS dense
                    FROM nh_candidates, q
                    WHERE scope=? AND (len(?::VARCHAR[])=0 OR list_contains(?::VARCHAR[], layer))
                )
                SELECT mid FROM scores WHERE lexical>0 OR dense>0.15
                ORDER BY greatest(lexical, dense) DESC, mid LIMIT ?
            """, [list(query.tokens), list(query.vector), query.namespace,
                  list(query.layers), list(query.layers), query.limit]).fetchall()
            return [r[0] for r in rows]

    def close(self) -> None:
        """Close the DuckDB connection after pending operations finish."""
        with self._lock:
            self._db.close()

    def __enter__(self) -> DuckDBRetrieval:
        """Return this scoped retrieval backend."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the backend on scope exit."""
        self.close()
