"""Durable multi-step workflow engine with SQLite checkpoints, step-level idempotency, crash recovery, and HITL resume."""

from __future__ import annotations

import inspect
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from nanoharness._sqlite import SQLiteBase


class HumanReviewPause(Exception):
    """Raised by a workflow node to pause execution and wait for human-in-the-loop (HITL) approval."""

    def __init__(
        self,
        payload: dict[str, Any],
        message: str = "Paused for human review.",
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        """Store review payload and optional approval expiration TTL."""
        super().__init__(message)
        self.payload = payload
        self.ttl_seconds = int(ttl_seconds) if ttl_seconds is not None else None


class StepUnresolvedError(RuntimeError):
    """The step is running or its outcome needs external reconciliation."""


class ApprovalExpiredError(RuntimeError):
    """Raised when attempting to resume a `waiting_human` workflow whose approval TTL has expired."""


@dataclass
class WorkflowRunState:
    """Persistent state snapshot of a durable workflow execution."""

    run_id: str
    status: str
    completed_nodes: list[str] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    pause_payload: dict[str, Any] = field(default_factory=dict)
    side_effects: dict[str, Any] = field(default_factory=dict)
    pause_expires_at: int = 0
    error: str = ""
    updated_at: int = 0


class CheckpointStore(Protocol):
    """Persistence contract for durable workflow recovery and exclusive step ownership."""

    def load(self, run_id: str) -> WorkflowRunState | None:
        """Read a checkpoint and its committed side effects."""
        ...

    def save(self, run: WorkflowRunState) -> None:
        """Atomically replace a checkpoint with a snapshot of the supplied state."""
        ...

    def claim_step(self, run_id: str, key: str) -> tuple[bool, Any]:
        """Durably claim or return a cached result, raising StepUnresolvedError on contention."""
        ...

    def save_side_effect(self, run_id: str, idempotency_key: str, result: Any) -> None:
        """Persist the first result and release the corresponding claim atomically."""
        ...


class SQLiteCheckpointStore(SQLiteBase):
    """SQLite persistence layer for workflow checkpoints, idempotent side effects, and crash recovery."""

    def __init__(self, db_path: Path | str = ":memory:", *, synchronous: str = "NORMAL") -> None:
        """Initialize the thread-safe WAL checkpoint store."""
        super().__init__(db_path, synchronous=synchronous)
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the `workflow_checkpoints` and `workflow_side_effects` tables."""
        with self._write_session() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    completed_nodes_json TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    pause_payload_json TEXT NOT NULL,
                    pause_expires_at INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workflow_step_claims (
                    run_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    claimed_at INTEGER NOT NULL,
                    PRIMARY KEY (run_id, idempotency_key)
                );
                CREATE TABLE IF NOT EXISTS workflow_side_effects (
                    run_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    PRIMARY KEY (run_id, idempotency_key)
                );
                """
            )
            conn.commit()

    def save(self, run: WorkflowRunState) -> None:
        """Upsert a workflow checkpoint atomically."""
        now = int(time.time())
        run.updated_at = now
        with self._write_session() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workflow_checkpoints (
                    run_id, status, completed_nodes_json, state_json,
                    pause_payload_json, pause_expires_at, error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.status,
                    json.dumps(run.completed_nodes, ensure_ascii=False),
                    json.dumps(run.state, ensure_ascii=False, default=str),
                    json.dumps(run.pause_payload, ensure_ascii=False, default=str),
                    int(run.pause_expires_at or 0),
                    run.error,
                    now,
                ),
            )
            conn.commit()

    def get_side_effect(self, run_id: str, idempotency_key: str) -> tuple[bool, Any]:
        """Look up a previously committed idempotent side-effect result."""
        with self._read_session() as conn:
            row = conn.execute(
                "SELECT result_json FROM workflow_side_effects WHERE run_id = ? AND idempotency_key = ?",
                (run_id, idempotency_key),
            ).fetchone()
            if row is None:
                return False, None
            return True, json.loads(row["result_json"])

    def claim_step(self, run_id: str, key: str) -> tuple[bool, Any]:
        """Return (claimed, cached result). Persist ownership before calling external code."""
        with self._write_session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            found, result = self.get_side_effect(run_id, key)
            if found:
                conn.commit()
                return False, result
            cur = conn.execute(
                "INSERT OR IGNORE INTO workflow_step_claims VALUES (?, ?, ?)",
                (run_id, key, int(time.time())),
            )
            if cur.rowcount != 1:
                raise StepUnresolvedError(
                    f"Step {run_id}/{key} is running or unresolved. Reconcile before resuming."
                )
            conn.commit()
            return True, None

    def save_side_effect(self, run_id: str, idempotency_key: str, result: Any) -> None:
        """Commit a step result, including a manually reconciled outcome. Never overwrite a result."""
        now = int(time.time())
        with self._write_session() as conn:
            conn.execute(
                """
                INSERT INTO workflow_side_effects (
                    run_id, idempotency_key, result_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (run_id, idempotency_key, json.dumps(result, ensure_ascii=False, default=str), now),
            )
            conn.execute(
                "DELETE FROM workflow_step_claims WHERE run_id = ? AND idempotency_key = ?",
                (run_id, idempotency_key),
            )
            conn.commit()

    def list_side_effects(self, run_id: str) -> dict[str, Any]:
        """Return all committed side-effect results for a workflow run."""
        with self._read_session() as conn:
            rows = conn.execute(
                "SELECT idempotency_key, result_json FROM workflow_side_effects WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            return {str(r["idempotency_key"]): json.loads(r["result_json"]) for r in rows}

    def load(self, run_id: str) -> WorkflowRunState | None:
        """Load a previously checkpointed workflow run and its committed side effects."""
        with self._read_session() as conn:
            row = conn.execute(
                "SELECT * FROM workflow_checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            effects = self.list_side_effects(run_id)
            return WorkflowRunState(
                run_id=row["run_id"],
                status=row["status"],
                completed_nodes=json.loads(row["completed_nodes_json"] or "[]"),
                state=json.loads(row["state_json"] or "{}"),
                pause_payload=json.loads(row["pause_payload_json"] or "{}"),
                side_effects=effects,
                pause_expires_at=int(row["pause_expires_at"] or 0),
                error=row["error"] or "",
                updated_at=int(row["updated_at"]),
            )


class WorkflowContext:
    """Execution context for checkpointed steps with durable claims."""

    def __init__(self, *, run: WorkflowRunState, store: CheckpointStore, node_name: str) -> None:
        """Bind context to the active workflow run and checkpoint store."""
        self.run_id = run.run_id
        self.node_name = node_name
        self._run = run
        self._store = store

    def step_once(self, idempotency_key: str, fn: Callable[[], Any]) -> Any:
        """Reuse committed results and refuse retries while an outcome is unknown.

        A crash or exception leaves the claim in place. After verifying the external
        outcome, use store.save_side_effect to record it before resuming the run.
        """
        key = str(idempotency_key).strip()
        if not key:
            raise ValueError("idempotency_key must be non-empty.")
        claimed, cached = self._store.claim_step(self.run_id, key)
        if not claimed:
            self._run.side_effects[key] = cached
            return cached
        result = fn()
        self._store.save_side_effect(self.run_id, key, result)
        self._run.side_effects[key] = result
        return result


class DurableWorkflow:
    """Deterministic multi-node pipeline with SQLite checkpoints, step-level idempotency, and HITL resume."""

    def __init__(self, checkpoint_store: CheckpointStore | None = None) -> None:
        """Initialize the durable workflow engine."""
        self.store = checkpoint_store if checkpoint_store is not None else SQLiteCheckpointStore(":memory:")
        self._nodes: list[tuple[str, Callable[..., dict[str, Any] | None]]] = []

    def add_node(self, name: str, fn: Callable[..., dict[str, Any] | None]) -> "DurableWorkflow":
        """Append a named processing node accepting either `(state)` or `(state, ctx)`."""
        self._nodes.append((name.strip(), fn))
        return self

    @staticmethod
    def map_bounded(
        items: list[Any],
        fn: Callable[[Any], Any],
        *,
        max_workers: int = 3,
    ) -> list[Any]:
        """Run a fan-out step with bounded wave concurrency to protect upstream rate limits."""
        if not items:
            return []
        workers = max(1, min(int(max_workers), len(items)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))

    @staticmethod
    def _invoke_node(fn: Callable[..., dict[str, Any] | None], state: dict[str, Any], ctx: WorkflowContext) -> dict[str, Any] | None:
        """Invoke a workflow node with `(state)` or `(state, ctx)` depending on its arity."""
        sig = inspect.signature(fn)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(positional) >= 2:
            return fn(state, ctx)
        return fn(state)

    def _execute_from_checkpoint(self, run: WorkflowRunState, *, fresh: bool = False) -> WorkflowRunState:
        """Execute remaining uncompleted nodes, checkpointing after every completed node."""
        run.status = "running"
        run.error = ""
        run.pause_expires_at = 0
        if not fresh:
            self.store.save(run)

        for index, (node_name, fn) in enumerate(self._nodes):
            if node_name in run.completed_nodes:
                continue
            ctx = WorkflowContext(run=run, store=self.store, node_name=node_name)
            try:
                patch = self._invoke_node(fn, dict(run.state), ctx)
                if isinstance(patch, dict):
                    run.state.update(patch)
                run.completed_nodes.append(node_name)
                run.pause_payload = {}
                # The final checkpoint also records completion.
                if index + 1 < len(self._nodes):
                    self.store.save(run)
            except StepUnresolvedError:
                # A concurrent caller must not replace the owner's checkpoint with a failure.
                raise
            except HumanReviewPause as pause:
                run.status = "waiting_human"
                run.pause_payload = dict(pause.payload)
                run.pause_expires_at = (
                    int(time.time()) + pause.ttl_seconds if pause.ttl_seconds is not None else 0
                )
                self.store.save(run)
                return run
            except Exception as exc:
                run.status = "failed"
                run.error = f"Node '{node_name}' failed: {exc}"
                self.store.save(run)
                return run

        run.status = "completed"
        self.store.save(run)
        return run

    def run(self, initial_state: dict[str, Any] | None = None, *, run_id: str | None = None) -> WorkflowRunState:
        """Start a new workflow run or recover an interrupted run from its last checkpoint."""
        rid = run_id or f"wf_{uuid.uuid4().hex[:10]}"
        existing = self.store.load(rid)
        if existing is not None:
            if existing.status == "completed":
                return existing
            if initial_state:
                existing.state.update(initial_state)
            return self._execute_from_checkpoint(existing)

        run = WorkflowRunState(
            run_id=rid,
            status="running",
            completed_nodes=[],
            state=dict(initial_state or {}),
        )
        return self._execute_from_checkpoint(run, fresh=True)

    def resume(
        self,
        run_id: str,
        *,
        human_input: dict[str, Any] | None = None,
        now_ts: int | None = None,
    ) -> WorkflowRunState:
        """Resume a `waiting_human` or `failed` workflow run, enforcing optional approval TTL."""
        run = self.store.load(run_id)
        if run is None:
            raise ValueError(f"Workflow run not found: {run_id}")
        now = int(now_ts if now_ts is not None else time.time())
        if run.status == "waiting_human" and run.pause_expires_at > 0 and now > run.pause_expires_at:
            run.status = "expired"
            run.error = f"Human approval window expired at {run.pause_expires_at}."
            self.store.save(run)
            raise ApprovalExpiredError(run.error)
        if human_input:
            run.state["human_input"] = dict(human_input)
            run.state.update(human_input)
        return self._execute_from_checkpoint(run)
