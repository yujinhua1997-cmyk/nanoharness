"""Three-layer SQLite memory store with FTS5 BM25 + CJK 2-gram RRF, time decay, and conflict resolution."""

from __future__ import annotations

import array
import functools
import hmac
import json
import logging
import math
import re
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable

from nanoharness._sqlite import SQLiteBase
from nanoharness.retrieval import IndexChange, RetrievalBackend, RetrievalQuery

_log = logging.getLogger(__name__)
_INSERT_MESSAGE = (
    "INSERT INTO messages (session_id, role, content, metadata_json, created_at) VALUES (?, ?, ?, ?, ?)"
)
_TOUCH_SESSION = "UPDATE sessions SET updated_at = ? WHERE session_id = ?"


DEFAULT_CONFLICT_POLARITY_GROUPS: list[tuple[set[str], set[str]]] = [
    (
        {"prefer", "allow", "enable", "focus", "include", "偏好", "只看", "优先", "允许", "启用"},
        {"avoid", "block", "disable", "exclude", "ban", "避开", "禁止", "排除", "拒绝", "关闭"},
    ),
]


def _tokenize_hybrid(text: str, synonyms: dict[str, list[str]] | None = None) -> set[str]:
    """Produce ASCII words plus CJK 2-grams with optional synonym expansion."""
    lower = text.lower()
    tokens: set[str] = set()
    for word in re.findall(r"[a-z0-9_.:/-]{2,}", lower):
        tokens.add(word)
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(run) <= 4:
            tokens.add(run)
        if len(run) > 1:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    if synonyms:
        expanded: set[str] = set()
        for canonical, aliases in synonyms.items():
            all_terms = {canonical.lower(), *(a.lower() for a in aliases)}
            if any(t in tokens or (len(t) >= 2 and t in lower) for t in all_terms):
                expanded.update(all_terms)
        tokens.update(expanded)
    return tokens


def _encode_vector(values: list[float]) -> bytes:
    """Pack a little-endian float32 vector for SQLite."""
    buf = array.array("f", values)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def _decode_vector(row: sqlite3.Row | dict[str, Any]) -> array.array:
    """Read float32 vectors and tolerate missing or malformed legacy JSON."""
    try:
        buf = array.array("f")
        if row["embedding_blob"]:
            buf.frombytes(row["embedding_blob"])
            if sys.byteorder != "little":
                buf.byteswap()
        elif row["embedding_json"]:
            buf.extend(json.loads(row["embedding_json"]))
        return buf
    except (ValueError, TypeError, OverflowError):
        return array.array("f")


def _public_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    """Keep internal binary storage out of JSON-compatible memory records."""
    result = dict(row)
    result.pop("embedding_blob", None)
    return result


class SQLiteMemoryStore(SQLiteBase):
    """Zero-dependency SQLite store for 3-layer agent memory and multi-turn chat sessions."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        *,
        synchronous: str = "NORMAL",
        synonyms: dict[str, list[str]] | None = None,
        conflict_polarity_groups: list[tuple[set[str], set[str]]] | None = None,
        decay_half_life_days: float = 30.0,
        embedding_fn: Callable[[str], list[float]] | None = None,
        use_token_index: bool = True,
        retrieval_backend: RetrievalBackend | None = None,
        candidate_limit: int = 250,
        max_vector_scan: int = 2000,
        retrieval_mode: str = "vector",
        retrieval_fallback: bool = True,
    ) -> None:
        """Initialize SQLite memory, session, and proposal tables (with optional dense `embedding_fn`)."""
        if retrieval_mode not in ("vector", "all"):
            raise ValueError("retrieval_mode must be 'vector' or 'all'")
        if not 1 <= candidate_limit <= 800:
            raise ValueError("candidate_limit must be between 1 and 800")
        super().__init__(db_path, synchronous=synchronous)
        self.retrieval_backend = retrieval_backend
        self.candidate_limit = candidate_limit
        self.max_vector_scan = max(0, int(max_vector_scan))
        self.retrieval_mode = retrieval_mode
        self.retrieval_fallback = retrieval_fallback
        self._sync_lock = threading.RLock()
        self.synonyms = dict(synonyms or {})
        self.conflict_groups = list(
            conflict_polarity_groups
            if conflict_polarity_groups is not None
            else DEFAULT_CONFLICT_POLARITY_GROUPS
        )
        self.decay_half_life_days = max(1.0, float(decay_half_life_days))
        self.embedding_fn = embedding_fn
        self.use_token_index = use_token_index
        self._fts_enabled = False
        # Cache only small base-token sets and keep the cache private to each store.
        self._cached_tokens = functools.lru_cache(maxsize=512)(_tokenize_hybrid)
        self._init_schema()
        if self.retrieval_backend is not None:
            self._init_retrieval()

    def _init_schema(self) -> None:
        """Create session, message, memory, and optional FTS5 virtual tables."""
        with self._write_session() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    compacted_before_id INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id ASC);

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    layer TEXT NOT NULL DEFAULT 'semantic',
                    category TEXT NOT NULL DEFAULT 'general',
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'agent',
                    confidence REAL NOT NULL DEFAULT 0.9,
                    superseded INTEGER NOT NULL DEFAULT 0,
                    embedding_json TEXT NOT NULL DEFAULT '',
                    embedding_blob BLOB,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_layer ON memories(layer, superseded, updated_at DESC);

                CREATE INDEX IF NOT EXISTS idx_memory_recent
                    ON memories(updated_at DESC, id DESC) WHERE superseded=0;
                CREATE INDEX IF NOT EXISTS idx_memory_layer_recent
                    ON memories(layer, updated_at DESC, id DESC) WHERE superseded=0;
                CREATE INDEX IF NOT EXISTS idx_memories_active_key
                    ON memories(layer, mem_key, id DESC) WHERE superseded = 0;

                CREATE TABLE IF NOT EXISTS pending_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    signature TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    consumed INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_proposals_expires ON pending_proposals(expires_at);
                """
            )
            # Safe schema migration for older DBs missing embedding_json
            cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
            if "embedding_blob" not in cols:
                conn.execute("ALTER TABLE memories ADD COLUMN embedding_blob BLOB")
            if "embedding_json" not in cols:
                conn.execute("ALTER TABLE memories ADD COLUMN embedding_json TEXT NOT NULL DEFAULT ''")
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                        mem_id UNINDEXED,
                        mem_key,
                        mem_value,
                        category
                    )
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            conn.commit()
            # The schema and its initial contents must become visible together.
            conn.execute("BEGIN IMMEDIATE")
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_tokens'"
            ).fetchone():
                conn.execute(
                    "CREATE TABLE memory_tokens (token TEXT NOT NULL, mem_id INTEGER NOT NULL, "
                    "PRIMARY KEY(token, mem_id)) WITHOUT ROWID"
                )
                conn.execute("CREATE INDEX idx_tokens_mem ON memory_tokens(mem_id)")
                for row in conn.execute(
                    "SELECT id, mem_key, mem_value, category FROM memories WHERE superseded=0"
                ):
                    self._index_tokens(conn, *row)
            conn.commit()

    @staticmethod
    def _index_tokens(conn: sqlite3.Connection, mid: int, key: str, value: str, category: str) -> None:
        """Store only configuration-independent tokens, shared across store instances."""
        tokens = _tokenize_hybrid(f"{key} {value} {category}")
        conn.executemany("INSERT INTO memory_tokens(token, mem_id) VALUES (?, ?)",
                         ((token, mid) for token in tokens))

    def _init_retrieval(self) -> None:
        """Track only the latest change per ID, including writes by SQLite-only clients."""
        with self._write_session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("CREATE TABLE IF NOT EXISTS retrieval_source (id INTEGER PRIMARY KEY, scope TEXT)")
            row = conn.execute("SELECT scope FROM retrieval_source WHERE id=1").fetchone()
            if row:
                self._namespace = row[0]
            else:
                self._namespace = uuid.uuid4().hex
                conn.execute("INSERT INTO retrieval_source VALUES (1, ?)", (self._namespace,))
                conn.execute("CREATE TABLE retrieval_changes (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                             "mid INTEGER UNIQUE NOT NULL)")
                conn.execute("INSERT INTO retrieval_changes(mid) SELECT id FROM memories WHERE superseded=0")
                for event, ref in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
                    conn.execute(f"""
                        CREATE TRIGGER track_memory_{event} AFTER {event} ON memories BEGIN
                            DELETE FROM retrieval_changes WHERE mid={ref}.id;
                            INSERT INTO retrieval_changes(mid) VALUES ({ref}.id);
                        END
                    """)
            conn.commit()

    def sync_retrieval(self) -> int:
        """Catch up an optional candidate database without holding SQLite during backend I/O."""
        backend = self.retrieval_backend
        if backend is None:
            raise ValueError("No retrieval backend configured")
        with self._sync_lock:
            previous = backend.revision(self._namespace)
            with self._read_session() as conn:
                target = conn.execute("SELECT coalesce(max(seq),0) FROM retrieval_changes").fetchone()[0]
            if previous > target:
                raise RuntimeError("Candidate database is ahead of the source")
            while previous < target:
                with self._read_session() as conn:
                    rows = conn.execute("""
                        SELECT c.seq, c.mid, m.layer, m.mem_key, m.mem_value, m.category, m.embedding_json, m.embedding_blob
                        FROM retrieval_changes AS c
                        LEFT JOIN memories AS m ON m.id=c.mid AND m.superseded=0
                        WHERE c.seq>? AND c.seq<=? ORDER BY c.seq LIMIT 512
                    """, (previous, target)).fetchall()
                if not rows:
                    raise RuntimeError("Source changed during synchronization")
                changes = []
                for r in rows:
                    if r["layer"] is None:
                        changes.append(IndexChange(r["mid"], ""))
                        continue
                    tokens = _tokenize_hybrid(f"{r['mem_key']} {r['mem_value']} {r['category']}")
                    vec = tuple(_decode_vector(r))
                    changes.append(IndexChange(r["mid"], r["layer"], tuple(sorted(tokens)), vec))
                revision = rows[-1]["seq"]
                backend.apply(self._namespace, previous, revision, changes)
                previous = revision
            return previous

    def _external_candidates(
        self, tokens: set[str], vector: list[float], layers: list[str] | None
    ) -> tuple[int, list[int]] | None:
        """Fetch bounded, revision-checked IDs with optional local fallback."""
        backend = self.retrieval_backend
        assert backend is not None
        try:
            revision = self.sync_retrieval()
            query = RetrievalQuery(self._namespace, revision, tuple(sorted(tokens)), tuple(vector),
                                   tuple(layers or ()), self.candidate_limit)
            ids = backend.search(query)
            if len(ids) > query.limit or any(type(mid) is not int or not 0 < mid < 2**63 for mid in ids):
                raise ValueError("Invalid candidate IDs")
            return revision, list(dict.fromkeys(ids))
        except Exception as exc:
            if not self.retrieval_fallback:
                raise
            _log.warning("Using local retrieval after backend failure (%s)", type(exc).__name__)
            return None

    # ---------- Session & Messages ----------

    def create_session(self, title: str = "New Session", session_id: str | None = None) -> dict[str, Any]:
        """Create a new persistent conversation session."""
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        now = int(time.time())
        with self._write_session() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, title, summary, compacted_before_id, created_at, updated_at) "
                "VALUES (?, ?, '', 0, ?, ?) ON CONFLICT(session_id) DO NOTHING",
                (sid, title, now, now),
            )
            conn.commit()
        return self.get_session(sid) or {"session_id": sid, "title": title}

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Fetch session metadata including rolling summary and compaction watermark."""
        with self._read_session() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            return dict(row) if row else None

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Append a conversation message and update the session timestamp."""
        now = int(time.time())
        row = (session_id, role, content, json.dumps(metadata or {}, ensure_ascii=False), now)
        with self._write_session() as conn:
            cur = conn.execute(_INSERT_MESSAGE, row)
            conn.execute(_TOUCH_SESSION, (now, session_id))
            conn.commit()
            return int(cur.lastrowid or 0)

    def add_messages(
        self, session_id: str, messages: Iterable[dict[str, Any]], *, create_session: bool = False,
    ) -> list[int]:
        """Append a batch atomically, optionally creating the session, and return ordered IDs."""
        now = int(time.time())
        rows = [(session_id, m["role"], m["content"], json.dumps(m.get("metadata") or {}, ensure_ascii=False), now)
                for m in messages]
        if not rows:
            return []
        with self._write_session() as conn:
            if create_session:
                conn.execute(
                    "INSERT INTO sessions (session_id, title, created_at, updated_at) "
                    "VALUES (?, 'New Session', ?, ?) ON CONFLICT(session_id) DO UPDATE SET updated_at=excluded.updated_at",
                    (session_id, now, now),
                )
            # Fetch each actual row ID, even when database triggers introduce gaps.
            ids = [int(conn.execute(_INSERT_MESSAGE, row).lastrowid or 0) for row in rows]
            if not create_session:
                conn.execute(_TOUCH_SESSION, (now, session_id))
            conn.commit()
            return ids

    def list_messages(
        self, session_id: str, *, after_id: int = 0, limit: int = 100, latest: bool = False
    ) -> list[dict[str, Any]]:
        """Return the first or latest page after the watermark, always in chronological order."""
        order = "DESC" if latest else "ASC"
        with self._read_session() as conn:
            rows = conn.execute(
                f"SELECT * FROM messages WHERE session_id = ? AND id > ? ORDER BY id {order} LIMIT ?",
                (session_id, int(after_id), int(limit)),
            ).fetchall()
            if latest:
                rows.reverse()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "id": r["id"],
                        "session_id": r["session_id"],
                        "role": r["role"],
                        "content": r["content"],
                        "metadata": json.loads(r["metadata_json"] or "{}"),
                        "created_at": r["created_at"],
                    }
                )
            return out

    def update_session_compaction(self, session_id: str, summary: str, compacted_before_id: int) -> None:
        """Update the rolling compaction summary and watermark for a session."""
        now = int(time.time())
        with self._write_session() as conn:
            conn.execute(
                "UPDATE sessions SET summary = ?, compacted_before_id = ?, updated_at = ? "
                "WHERE session_id = ? AND compacted_before_id < ?",
                (summary, int(compacted_before_id), now, session_id, int(compacted_before_id)),
            )
            conn.commit()

    # ---------- 3-Layer Memory + Conflict Resolution + Hybrid RRF ----------

    def _polarity_of(self, text: str) -> tuple[int, int] | None:
        """Return `(group_idx, side)` if text expresses a configured polarity."""
        lower = text.lower()
        for idx, (pos_terms, neg_terms) in enumerate(self.conflict_groups):
            has_pos = any(t in lower for t in pos_terms)
            has_neg = any(t in lower for t in neg_terms)
            if has_pos and not has_neg:
                return (idx, 1)
            if has_neg and not has_pos:
                return (idx, -1)
        return None

    def upsert_memory(
        self,
        *,
        mem_key: str,
        mem_value: str,
        layer: str = "semantic",
        category: str = "preference",
        source: str = "agent",
        confidence: float = 0.9,
        created_at: int | None = None,
    ) -> dict[str, Any]:
        """Store or update a memory entry and supersede opposite-polarity conflicts."""
        layer_clean = layer if layer in ("semantic", "episodic", "procedural") else "semantic"
        now = int(created_at if created_at is not None else time.time())
        new_pol = self._polarity_of(f"{mem_key} {mem_value}")
        new_tokens = _tokenize_hybrid(f"{mem_key} {mem_value}", self.synonyms)
        emb_blob = None
        if self.embedding_fn is not None:
            try:
                vec = self.embedding_fn(f"{mem_key} {mem_value} {category}")
                if vec:
                    emb_blob = _encode_vector(vec)
            except Exception:
                emb_blob = None

        with self._write_session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            # Supersede opposite-polarity semantic memories sharing key or significant token overlap
            if layer_clean == "semantic" and new_pol is not None:
                existing_rows = conn.execute(
                    "SELECT id, mem_key, mem_value FROM memories WHERE layer = 'semantic' AND superseded = 0"
                ).fetchall()
                for er in existing_rows:
                    old_pol = self._polarity_of(f"{er['mem_key']} {er['mem_value']}")
                    if old_pol is not None and old_pol[0] == new_pol[0] and old_pol[1] == -new_pol[1]:
                        old_tokens = _tokenize_hybrid(f"{er['mem_key']} {er['mem_value']}", self.synonyms)
                        overlap = {
                            t
                            for t in (new_tokens & old_tokens)
                            if t not in self.conflict_groups[new_pol[0]][0]
                            and t not in self.conflict_groups[new_pol[0]][1]
                        }
                        if er["mem_key"] == mem_key or len(overlap) >= 1:
                            conn.execute("UPDATE memories SET superseded = 1, updated_at = ? WHERE id = ?", (now, er["id"]))
                            conn.execute("DELETE FROM memory_tokens WHERE mem_id = ?", (er["id"],))
                            if self._fts_enabled:
                                conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (er["id"],))

            # Upsert exact (layer, mem_key) match if active
            same = conn.execute(
                "SELECT id FROM memories WHERE layer = ? AND mem_key = ? AND superseded = 0 ORDER BY id DESC LIMIT 1",
                (layer_clean, mem_key),
            ).fetchone()
            if same and layer_clean != "episodic":
                mem_id = int(same["id"])
                conn.execute("DELETE FROM memory_tokens WHERE mem_id = ?", (mem_id,))
                conn.execute(
                    "UPDATE memories SET mem_value = ?, category = ?, source = ?, confidence = ?, embedding_json = '', embedding_blob = ?, updated_at = ? WHERE id = ?",
                    (mem_value, category, source, float(confidence), emb_blob, now, mem_id),
                )
                if self._fts_enabled:
                    conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (mem_id,))
                    conn.execute(
                        "INSERT INTO memories_fts (mem_id, mem_key, mem_value, category) VALUES (?, ?, ?, ?)",
                        (mem_id, mem_key, mem_value, category),
                    )
            else:
                cur = conn.execute(
                    "INSERT INTO memories (layer, category, mem_key, mem_value, source, confidence, superseded, embedding_blob, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
                    (layer_clean, category, mem_key, mem_value, source, float(confidence), emb_blob, now, now),
                )
                mem_id = int(cur.lastrowid or 0)
                if self._fts_enabled:
                    conn.execute(
                        "INSERT INTO memories_fts (mem_id, mem_key, mem_value, category) VALUES (?, ?, ?, ?)",
                        (mem_id, mem_key, mem_value, category),
                    )
            self._index_tokens(conn, mem_id, mem_key, mem_value, category)
            conn.commit()
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
            return _public_row(row) if row else {}

    def _local_candidates(
        self, conn: sqlite3.Connection, layer_sql: str, layers: tuple[str, ...],
        tokens: set[str], dense: bool,
    ) -> set[int]:
        """Bound recent recall and preserve older selective token hits without scanning all rows."""
        window = self.candidate_limit
        if dense and self.max_vector_scan > window:
            # Probe only up to the threshold. Avoid copying thousands of IDs for large stores.
            larger = conn.execute(
                "SELECT 1 FROM memories WHERE superseded=0" + layer_sql + " LIMIT 1 OFFSET ?",
                (*layers, self.max_vector_scan),
            ).fetchone()
            if not larger:
                window = self.max_vector_scan
        recent = [r[0] for r in conn.execute(
            "SELECT id FROM memories WHERE superseded=0" + layer_sql +
            " ORDER BY updated_at DESC, id DESC LIMIT ?", (*layers, window)
        )]
        if not recent or dense or not tokens or len(tokens) > 12:
            return set(recent)

        found: set[int] = set()
        broad = False
        for term in sorted(tokens):
            # The postings table contains only active IDs. Join only for a layer constraint.
            source = "memory_tokens AS t"
            if layers:
                source += " JOIN memories AS m ON m.id=t.mem_id"
            postings = conn.execute(
                "SELECT mem_id FROM " + source + " WHERE t.token=?" + layer_sql +
                " ORDER BY t.mem_id DESC LIMIT ?", (term, *layers, self.candidate_limit + 1)
            ).fetchall()
            if len(postings) > self.candidate_limit:
                broad = True
            else:
                found.update(r[0] for r in postings)
        if broad:
            for mid in recent:
                if len(found) >= self.candidate_limit:
                    break
                found.add(mid)
        # Nonmatching recent rows cannot score in the lexical-only path.
        return set(sorted(found, reverse=True)[:self.candidate_limit])

    def search_memories(
        self,
        query: str,
        *,
        layers: list[str] | None = None,
        limit: int = 6,
        now_ts: int | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid search combining FTS5 BM25 + CJK/synonym overlap via RRF (k=60) and time decay."""
        if limit <= 0:
            return []
        q_tokens = _tokenize_hybrid(query, self.synonyms)
        q_vec = []
        q_norm = 0.0
        if self.embedding_fn is not None and query.strip():
            # User callbacks may perform network I/O. Never hold the connection lock here.
            try:
                q_vec = [float(x) for x in self.embedding_fn(query)]
                q_norm = math.sqrt(sum(x * x for x in q_vec))
            except Exception:
                q_vec, q_norm = [], 0.0

        # A synonym may match a substring absent from the base token index.
        aliases = {term.lower() for key, values in self.synonyms.items() for term in (key, *values)}
        indexed = self.use_token_index and q_tokens.isdisjoint(aliases)
        external = None
        if (self.retrieval_backend is not None and query.strip() and 0 < limit <= self.candidate_limit
                and (q_norm or self.retrieval_mode == "all") and q_tokens.isdisjoint(aliases)):
            external = self._external_candidates(q_tokens, q_vec if q_norm else [], layers)
        with self._read_session() as conn:
            if external is not None:
                current = conn.execute("SELECT coalesce(max(seq),0) FROM retrieval_changes").fetchone()[0]
                if current != external[0]:
                    if not self.retrieval_fallback:
                        raise RuntimeError("Source changed during search")
                    external = None
            fts_ids: list[int] = []
            if self._fts_enabled and query.strip():
                terms = re.findall(r"[A-Za-z0-9_\u4e00-\u9fff]+", query)
                if terms:
                    match = " OR ".join(f'"{t}"' for t in terms[:12])
                    try:
                        # Bound BM25 work even for ubiquitous terms, then rank within the window.
                        hits = conn.execute(
                            "SELECT mem_id, bm25(memories_fts) FROM memories_fts "
                            "WHERE memories_fts MATCH ? ORDER BY rowid DESC LIMIT 100", (match,)
                        )
                        ranked = sorted(hits, key=lambda hit: (hit[1], hit[0]))
                        fts_ids = [int(r[0]) for r in ranked]
                        if len(fts_ids) == 100 and len(terms) > 1:
                            # A frequent term must not bury an older exact multi-term match.
                            exact = " AND ".join(f'"{t}"' for t in terms[:12])
                            strong = conn.execute(
                                "SELECT mem_id FROM memories_fts WHERE memories_fts MATCH ? "
                                "ORDER BY rowid DESC LIMIT 100", (exact,)
                            )
                            fts_ids = list(dict.fromkeys([int(r[0]) for r in strong] + fts_ids))[:100]
                    except sqlite3.OperationalError:
                        pass

            layer_args = tuple(sorted(set(layers or ()) & {"semantic", "procedural", "episodic"}))
            if layers and not layer_args:
                return []
            layer_sql = " AND layer IN (" + ",".join("?" for _ in layer_args) + ")" if layers else ""
            if external is not None:
                ids = set(external[1])
            else:
                ids = self._local_candidates(
                    conn, layer_sql, layer_args, q_tokens if indexed else set(), bool(q_norm)
                )
                if not ids and not fts_ids:
                    return []
            ids.update(fts_ids)
            rows = []
            ordered = sorted(ids)
            # Keep below legacy SQLite's 999-parameter limit, even for dense scans.
            for offset in range(0, len(ordered), 900):
                block = ordered[offset:offset + 900]
                marks = ",".join("?" for _ in block)
                rows.extend(conn.execute(
                    f"SELECT * FROM memories WHERE superseded=0 AND id IN ({marks})" + layer_sql,
                    (*block, *layer_args)
                ))
            if layers:
                rows.sort(key=lambda row: (row["layer"], -row["updated_at"], row["id"]))
            else:
                rows.sort(key=lambda row: row["id"])

        if not rows:
            return []
        by_id = {r["id"] for r in rows}
        matches = (mid for mid in fts_ids if mid in by_id)
        bm25_ranks = {mid: rank for rank, mid in enumerate(matches, 1)}
        now = int(now_ts if now_ts is not None else time.time())

        # 2) Local hybrid token cosine rank list
        vec_scored: list[tuple[int, float]] = []
        for r in rows:
            if not q_tokens:
                break
            text = f"{r['mem_key']} {r['mem_value']} {r['category']}"
            doc_tokens = (self._cached_tokens(text) if not self.synonyms and len(text) <= 1024
                          else _tokenize_hybrid(text, self.synonyms))
            if not doc_tokens:
                sim = 0.0
            else:
                sim = len(q_tokens & doc_tokens) / math.sqrt(len(q_tokens) * len(doc_tokens))
            if sim > 0:
                vec_scored.append((r["id"], sim))
        vec_scored.sort(key=lambda x: x[1], reverse=True)
        vec_ranks = {mid: i + 1 for i, (mid, _) in enumerate(vec_scored)}

        dense_ranks: dict[int, int] = {}
        if q_norm > 0.0:
            dense_scored: list[tuple[int, float]] = []
            for r in rows:
                d_vec = _decode_vector(r)
                if len(d_vec) != len(q_vec):
                    continue
                d_norm = math.sqrt(sum(x * x for x in d_vec))
                if d_norm <= 0.0:
                    continue
                cos = sum(a * b for a, b in zip(q_vec, d_vec)) / (q_norm * d_norm)
                if cos > 0.15:
                    dense_scored.append((r["id"], cos))
            dense_scored.sort(key=lambda x: x[1], reverse=True)
            dense_ranks = {mid: i + 1 for i, (mid, _) in enumerate(dense_scored)}

        # 3) RRF (k=60) + exponential recency decay + confidence boost
        k = 60.0
        scored: list[tuple[float, sqlite3.Row]] = []
        for r in rows:
            mid = r["id"]
            rrf = 0.0
            if mid in bm25_ranks:
                rrf += 1.0 / (k + bm25_ranks[mid])
            if mid in vec_ranks:
                rrf += 1.0 / (k + vec_ranks[mid])
            if mid in dense_ranks:
                rrf += 1.0 / (k + dense_ranks[mid])
            if query.strip() and rrf == 0.0:
                continue
            age_days = max(0.0, (now - int(r["updated_at"])) / 86400.0)
            decay = math.exp(-math.log(2.0) * (age_days / self.decay_half_life_days))
            score = (rrf if rrf > 0 else 0.001) * (0.65 + 0.35 * decay) * (0.5 + 0.5 * float(r["confidence"]))
            scored.append((score, r))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [{**_public_row(item), "retrieval_score": round(score, 6)} for score, item in scored[:limit]]

    def list_memories(self, *, layer: str | None = None, include_superseded: bool = False) -> list[dict[str, Any]]:
        """List stored memories for inspection or administration."""
        with self._read_session() as conn:
            sql = "SELECT * FROM memories WHERE 1=1"
            params: list[Any] = []
            if layer:
                sql += " AND layer = ?"
                params.append(layer)
            if not include_superseded:
                sql += " AND superseded = 0"
            sql += " ORDER BY updated_at DESC, id DESC"
            return [_public_row(r) for r in conn.execute(sql, params)]

    # ---------- Persistent L3 Pending Proposals ----------

    def save_pending_proposal(self, *, proposal_id: str, signature: str, expires_at: int) -> None:
        """Persist a signed L3 proposal to SQLite and prune stale expired proposals."""
        now = int(time.time())
        with self._write_session() as conn:
            conn.execute("DELETE FROM pending_proposals WHERE expires_at > 0 AND expires_at < ?", (now - 86400,))
            conn.execute(
                "INSERT OR REPLACE INTO pending_proposals (proposal_id, signature, expires_at, consumed, created_at) "
                "VALUES (?, ?, ?, 0, ?)",
                (proposal_id, signature, int(expires_at), now),
            )
            conn.commit()

    def consume_pending_proposal(
        self,
        *,
        proposal_id: str,
        provided_signature: str,
        expected_signature: str,
        now_ts: int,
    ) -> tuple[bool, str]:
        """Atomically verify HMAC, TTL, and one-time consumption of an L3 proposal in SQLite."""
        with self._write_session() as conn:
            row = conn.execute(
                "SELECT signature, expires_at, consumed FROM pending_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            if row is None:
                return False, f"Unknown or untrusted proposal_id: {proposal_id}"
            if int(row["consumed"]) != 0:
                return False, f"Proposal '{proposal_id}' has already been executed (replay blocked)."
            exp = int(row["expires_at"])
            if exp > 0 and now_ts > exp:
                return False, f"Proposal '{proposal_id}' has expired."
            stored_sig = str(row["signature"])
            if (
                not provided_signature
                or not hmac.compare_digest(provided_signature, expected_signature)
                or not hmac.compare_digest(provided_signature, stored_sig)
            ):
                return False, f"Proposal '{proposal_id}' signature verification failed (arguments or metadata tampered)."
            cur = conn.execute(
                "UPDATE pending_proposals SET consumed = 1 WHERE proposal_id = ? AND consumed = 0",
                (proposal_id,),
            )
            conn.commit()
            if cur.rowcount != 1:
                return False, f"Proposal '{proposal_id}' has already been executed (replay blocked)."
            return True, ""
