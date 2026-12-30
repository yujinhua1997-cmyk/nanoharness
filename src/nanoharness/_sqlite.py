"""Thread-local SQLite WAL connections with serialized writes and coordinated shutdown."""

from __future__ import annotations

import os
import sqlite3
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class _SharedWriteLock:
    """Keep a weak-referenceable owner for one file's reentrant writer lock."""

    def __init__(self) -> None:
        """Create a lock shared by stores in one process."""
        self.lock = threading.RLock()


_file_locks: weakref.WeakValueDictionary[tuple[int, str], _SharedWriteLock] = weakref.WeakValueDictionary()
_registry_lock = threading.Lock()


def _reset_file_locks() -> None:
    """Discard inherited locks even when another thread held the registry during fork."""
    global _file_locks, _registry_lock
    _registry_lock = threading.Lock()
    _file_locks = weakref.WeakValueDictionary()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_file_locks)


def _get_file_write_lock(pid: int, path: str) -> _SharedWriteLock:
    """Return the sole live writer lock for this canonical path and process."""
    key = (pid, os.path.realpath(path))
    with _registry_lock:
        owner = _file_locks.get(key)
        if owner is None:
            owner = _SharedWriteLock()
            _file_locks[key] = owner
        return owner


def _close_all(conns: list[sqlite3.Connection], pid: int) -> None:
    """Release remaining connections without touching a parent's handles after fork."""
    if os.getpid() == pid:
        while conns:
            try:
                conns.pop().close()
            except sqlite3.Error:
                pass


class _ThreadHandle:
    """Own a thread's file connection until thread exit or store shutdown."""

    def __init__(self, conn: sqlite3.Connection, owner: SQLiteBase) -> None:
        """Arrange cleanup without keeping the store alive."""
        self.conn = conn
        weakref.finalize(self, _ThreadHandle.release, weakref.ref(owner), conn)

    @staticmethod
    def release(ref: weakref.ReferenceType[SQLiteBase], conn: sqlite3.Connection) -> None:
        """Retire connections belonging to short-lived worker threads."""
        owner = ref()
        if owner is not None and os.getpid() == owner._pid:
            with owner._state:
                if conn in owner._all_conns:
                    owner._all_conns.remove(conn)
                    conn.close()


class SQLiteBase:
    """Use one connection per file worker and a single locked in-memory connection."""

    def __init__(self, db_path: Path | str = ":memory:", *, busy_timeout_ms: int = 5000,
                 synchronous: str = "NORMAL") -> None:
        """Set up the store and enable persistent WAL mode once per file."""
        if not isinstance(synchronous, str) or synchronous.upper() not in ("NORMAL", "FULL", "OFF"):
            raise ValueError("synchronous must be NORMAL, FULL or OFF")
        self.synchronous = synchronous.upper()
        self.db_path = str(db_path)
        self.busy_timeout_ms = max(100, int(busy_timeout_ms))
        self._pid = os.getpid()
        self._memory = self.db_path == ":memory:"
        self._lock_ref = None if self._memory else _get_file_write_lock(self._pid, self.db_path)
        self._lock = self._lock_ref.lock if self._lock_ref else threading.RLock()
        self._state = threading.Condition(threading.RLock())
        self._local = threading.local()
        self._active = 0
        self._closed = False
        self._all_conns: list[sqlite3.Connection] = []
        self._finalizer = weakref.finalize(self, _close_all, self._all_conns, self._pid)
        if not self._memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = self._connect(initial=True)

    def _connect(self, *, initial: bool = False) -> sqlite3.Connection:
        """Configure connection-local pragmas once and track the handle for shutdown."""
        conn = sqlite3.connect(self.db_path, timeout=self.busy_timeout_ms / 1000, check_same_thread=False)
        try:
            conn.row_factory = sqlite3.Row
            # sqlite3.connect(timeout=...) installs the SQLite busy timeout in milliseconds.
            conn.execute("PRAGMA temp_store=MEMORY")
            if not self._memory:
                if initial:
                    conn.execute("PRAGMA journal_mode=WAL").fetchone()
                self._local.handle = _ThreadHandle(conn, self)
            conn.execute(f"PRAGMA synchronous={self.synchronous}")
            with self._state:
                self._all_conns.append(conn)
            return conn
        except BaseException:
            conn.close()
            raise

    def _check_process(self) -> None:
        """Reject inherited handles before acquiring any lock."""
        if os.getpid() != self._pid:
            raise RuntimeError("SQLite store inherited across fork. Open a new store in this process.")

    @contextmanager
    def _lease(self) -> Iterator[sqlite3.Connection]:
        """Pin a connection against concurrent close without holding the state lock during SQL."""
        self._check_process()
        depth = getattr(self._local, "depth", 0)
        if not depth:
            with self._state:
                if self._closed:
                    raise RuntimeError("SQLite store is closed.")
                self._active += 1
        self._local.depth = depth + 1
        try:
            if self._memory:
                yield self._conn
            else:
                handle = getattr(self._local, "handle", None)
                yield handle.conn if handle is not None else self._connect()
        finally:
            self._local.depth = depth
            if not depth:
                with self._state:
                    self._active -= 1
                    if self._closed and not self._active:
                        self._state.notify_all()

    @contextmanager
    def _read_session(self) -> Iterator[sqlite3.Connection]:
        """Read concurrently in WAL mode, serializing access only for shared memory."""
        with self._lease() as conn:
            if self._memory:
                with self._lock:
                    yield conn
            else:
                yield conn

    @contextmanager
    def _write_session(self) -> Iterator[sqlite3.Connection]:
        """Serialize writers and roll back failed transactions before reusing the connection."""
        with self._lease() as conn, self._lock:
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.rollback()
                raise

    _session = _write_session

    def close(self) -> None:
        """Exclude new operations, drain current sessions and close every connection."""
        self._check_process()
        if getattr(self._local, "depth", 0):
            raise RuntimeError("Cannot close SQLite store inside an active session.")
        with self._state:
            self._closed = True
            while self._active:
                self._state.wait()
            self._finalizer()
            self._lock_ref = None

    def __enter__(self) -> Any:
        """Return this store for scoped use."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Release all SQLite resources."""
        self.close()
