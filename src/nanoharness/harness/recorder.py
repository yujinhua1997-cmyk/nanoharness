"""Black-box flight recorder, zero-token offline replay, benchmark matrix, and OTel 1.28 exporter."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
import uuid
import weakref
from collections import deque
from pathlib import Path
from typing import Any, Iterable

from nanoharness._http import _KeepAlivePool
from nanoharness.persistence import RunBackend, RunRow, SQLiteRunBackend
from nanoharness._version import __version__
from nanoharness.harness.hooks import HookManager
from nanoharness.harness.permissions import PermissionGateway, ToolRiskTier
from nanoharness.harness.verifier import RuntimeVerifier, redact_secrets


class _OTLPTransport:
    """Own pooled sockets and a bounded dispatcher without retaining the recorder."""

    def __init__(self) -> None:
        """Create the pool on first export and defer thread creation until first enqueue."""
        self.pid = os.getpid()
        self.pool = _KeepAlivePool(size=4)
        self.condition = threading.Condition()
        self.pending: deque[tuple[urllib.request.Request, float, int]] = deque(maxlen=64)
        self.worker: threading.Thread | None = None
        self.closed = False

    def send(self, req: urllib.request.Request, timeout: float, count: int) -> dict[str, Any]:
        """Drain the collector response so a successful socket can be reused."""
        try:
            with self.pool.request(req, float(timeout)) as resp:
                resp.read()
                return {"ok": 200 <= resp.status < 300, "status_code": resp.status, "spans_sent": count}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "spans_sent": 0}

    def enqueue(self, req: urllib.request.Request, timeout: float, count: int) -> dict[str, Any]:
        """Accept a prepared request without waiting for capacity or network I/O."""
        with self.condition:
            if self.closed:
                return {"ok": False, "dropped": True, "error": "OTLP dispatcher closed"}
            if len(self.pending) == self.pending.maxlen:
                return {"ok": False, "dropped": True, "error": "OTLP background queue full"}
            if self.worker is None:
                worker = threading.Thread(target=self._dispatch, name="nanoharness-otlp", daemon=True)
                worker.start()
                self.worker = worker
            self.pending.append((req, timeout, count))
            self.condition.notify()
        return {"ok": True, "queued": True, "spans_sent": count}

    def _dispatch(self) -> None:
        """Drain accepted jobs outside the queue lock, stopping when closed and empty."""
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                job = self.pending.popleft()
            self.send(*job)
            del job

    def close(self) -> None:
        """Allow a short drain, discard remaining jobs and close idle or returning sockets."""
        if os.getpid() != self.pid:
            return
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.worker is not None and self.worker is not threading.current_thread():
            self.worker.join(timeout=1.0)
        with self.condition:
            self.pending.clear()
        self.pool.close()


class FlightRecorder:
    """Record sanitized trajectories for offline replay and telemetry export."""

    def __init__(self, db_path: Path | str = ":memory:", tapes_dir: Path | None = None,
                 *, synchronous: str = "NORMAL", backend: RunBackend | None = None) -> None:
        """Own the default SQLite store or borrow an explicitly provided backend."""
        if backend is not None and (str(db_path) != ":memory:" or synchronous != "NORMAL"):
            raise ValueError("Configure path and durability on the injected backend")
        self._owned = SQLiteRunBackend(db_path, synchronous=synchronous) if backend is None else None
        self.backend = backend if backend is not None else self._owned
        self.db_path = self._owned.db_path if self._owned else None
        self.synchronous = self._owned.synchronous if self._owned else None
        self.tapes_dir = tapes_dir
        self._pid = os.getpid()
        self._mirror_lock = threading.Lock()
        self._transport_lock = threading.Lock()
        self._transport: _OTLPTransport | None = None
        self._transport_finalizer: weakref.finalize | None = None
        self._closed = False

    def _read_session(self) -> Any:
        """Expose the default SQLite session for existing database diagnostics."""
        if self._owned is None:
            raise RuntimeError("This recorder uses an external backend")
        return self._owned._read_session()

    def _store(self) -> RunBackend:
        """Reject operations after leaving the recorder scope."""
        if os.getpid() != self._pid:
            raise RuntimeError("Open a new recorder after fork")
        if self._closed or self.backend is None:
            raise RuntimeError("Flight recorder is closed")
        return self.backend

    def close(self) -> None:
        """Stop telemetry and close the internally created database."""
        if os.getpid() != self._pid:
            raise RuntimeError("Open a new recorder after fork")
        with self._transport_lock:
            self._closed = True
            finalizer = self._transport_finalizer
        if finalizer is not None:
            finalizer()
        if self._owned is not None:
            self._owned.close()

    def __enter__(self) -> FlightRecorder:
        """Return this recorder for scoped use."""
        return self

    def __exit__(self, *args: object) -> None:
        """Release recorder resources."""
        self.close()

    @staticmethod
    def new_run_id() -> str:
        """Generate a unique run identifier."""
        return f"nhrun_{uuid.uuid4().hex[:10]}"

    @staticmethod
    def _prepare(record: dict[str, Any], *, materialize_clean: bool = True) -> tuple[dict[str, Any], RunRow]:
        """Strip approval signatures and redact tape secrets before crossing the backend boundary."""
        now = int(record.get("created_at") or time.time())
        clean = {**record, "created_at": now}
        # Copy before stripping signatures so live approval objects remain usable.
        tape = dict(clean.get("tape") or {})
        if "pending_actions" in tape:
            tape["pending_actions"] = [
                {k: v for k, v in action.items() if k != "signature"}
                for action in tape["pending_actions"]
            ]
        tape_json = redact_secrets(json.dumps(tape, ensure_ascii=False))
        if materialize_clean:
            clean["tape"] = json.loads(tape_json)
        else:
            clean.pop("tape", None)
        row = RunRow(
            str(clean["run_id"]), str(clean.get("session_id") or ""),
            str(clean.get("model_used") or ""), str(clean.get("status") or "completed"),
            int(clean.get("steps") or 0), int(clean.get("total_tokens") or 0),
            float(clean.get("cache_hit_rate") or 0.0), float(clean.get("estimated_cost_usd") or 0.0),
            bool(clean.get("grounded", True)), int(clean.get("elapsed_ms") or 0), tape_json, now,
        )
        return clean, row

    def save_run(self, record: dict[str, Any], *, return_clean: bool = True) -> dict[str, Any] | None:
        """Persist a run, optionally skipping deserialization of the sanitized return value."""
        backend = self._store()
        clean, row = self._prepare(record, materialize_clean=return_clean)
        backend.write((row,))
        if self.tapes_dir is not None:
            self._mirror([(clean, row)])
        return clean if return_clean else None

    def save_runs(self, records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate the full batch before one atomic write, then mirror to optional JSONL."""
        backend = self._store()
        prepared = [self._prepare(record) for record in records]
        if not prepared:
            return []
        backend.write([row for _, row in prepared])
        if self.tapes_dir is not None:
            self._mirror(prepared)
        return [clean for clean, _ in prepared]

    def _mirror(self, records: Iterable[tuple[dict[str, Any], RunRow]]) -> None:
        """Append complete JSONL batches with the already sanitized tape embedded verbatim."""
        if self.tapes_dir is None:
            return
        lines = []
        for clean, row in records:
            outer = {k: v for k, v in clean.items() if k != "tape"}
            prefix = json.dumps(outer, ensure_ascii=False)[:-1]
            lines.append(prefix + ', "tape": ' + row.tape_json + '}\n')
        data = "".join(lines)
        try:
            with self._mirror_lock:
                self.tapes_dir.mkdir(parents=True, exist_ok=True)
                with (self.tapes_dir / "tapes.jsonl").open("a", encoding="utf-8") as f:
                    f.write(data)
        except OSError:
            pass

    @staticmethod
    def _decode(row: RunRow) -> dict[str, Any]:
        """Convert a backend row to the original replay format."""
        result = row._asdict()
        result["grounded"] = bool(row.grounded)
        result["tape"] = json.loads(result.pop("tape_json") or "{}")
        return result

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Load a single recorded run and deserialize its tape."""
        row = self._store().get(run_id)
        return self._decode(row) if row is not None else None

    def list_runs(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """List the most recent recorded runs."""
        return [self._decode(row) for row in self._store().recent(int(limit))]

    def replay_run(
        self,
        run_id: str,
        *,
        max_allowed_tier: ToolRiskTier = ToolRiskTier.L2_EXTERNAL_SIDE_EFFECT,
        tier_map: dict[str, ToolRiskTier] | None = None,
        verifier: RuntimeVerifier | None = None,
    ) -> dict[str, Any]:
        """Deterministically replay a recorded trajectory at zero token cost under a new policy."""
        run = self.get_run(run_id)
        if not run:
            raise ValueError(f"Recorded run not found: {run_id}")

        tape = run.get("tape") or {}
        traces = list(tape.get("tool_traces") or [])
        final_reply = str(tape.get("final_reply") or "")
        user_msg = str(tape.get("user_message") or "")

        gateway = PermissionGateway(max_allowed_tier=max_allowed_tier, tier_map=tier_map or {})
        hooks = HookManager()
        ver_engine = verifier or RuntimeVerifier()

        replayed_steps: list[dict[str, Any]] = []
        violations: list[str] = []
        corpus: list[str] = []

        for tr in traces:
            tname = str(tr.get("tool") or "")
            targs = tr.get("arguments") if isinstance(tr.get("arguments"), dict) else {}
            perm = gateway.check(tname)
            hook_dec = hooks.run_pre_tool(tname, targs)
            allowed = perm.allowed and hook_dec.allowed
            if not allowed:
                violations.append(perm.reason or hook_dec.reason)
            corpus.append(str(tr.get("raw_output") or tr.get("result_preview") or ""))
            replayed_steps.append(
                {
                    "tool": tname,
                    "tier": perm.tier.name,
                    "allowed": allowed,
                    "reason": perm.reason or hook_dec.reason or "OK",
                }
            )

        saved_outputs = tape.get("tool_outputs")
        verify_corpus = [str(x) for x in saved_outputs] if isinstance(saved_outputs, list) and saved_outputs else corpus
        ver_res = ver_engine.verify(reply_text=final_reply, tool_outputs=verify_corpus, user_context=user_msg)
        return {
            "run_id": run_id,
            "replay_policy": max_allowed_tier.name,
            "replayed_tools": len(replayed_steps),
            "policy_compliant": len(violations) == 0,
            "policy_violations": violations,
            "verification": ver_res.to_dict(),
            "steps": replayed_steps,
        }

    def run_benchmark(
        self,
        *,
        limit: int = 20,
        tier_map: dict[str, ToolRiskTier] | None = None,
        verifier: RuntimeVerifier | None = None,
    ) -> dict[str, Any]:
        """Replay recent runs across L0 and L2 policies to compute compliance & grounding rates."""
        runs = self.list_runs(limit=limit)
        if not runs:
            return {"evaluated_runs": 0, "policies": {}}

        results: dict[str, Any] = {}
        for policy in (ToolRiskTier.L0_READ_ONLY, ToolRiskTier.L2_EXTERNAL_SIDE_EFFECT):
            compliant = 0
            grounded = 0
            for r in runs:
                rep = self.replay_run(
                    r["run_id"],
                    max_allowed_tier=policy,
                    tier_map=tier_map,
                    verifier=verifier,
                )
                if rep["policy_compliant"]:
                    compliant += 1
                if rep["verification"]["passed"]:
                    grounded += 1
            n = len(runs)
            results[policy.name] = {
                "policy_compliance_rate": round(compliant / n, 4),
                "grounding_pass_rate": round(grounded / n, 4),
            }
        return {"evaluated_runs": len(runs), "policies": results}

    def export_otel_spans(self, run_id: str) -> dict[str, Any]:
        """Export a recorded run as OpenTelemetry GenAI Semantic Conventions 1.28.0 spans."""
        run = self.get_run(run_id)
        if not run:
            raise ValueError(f"Recorded run not found: {run_id}")

        tape = run.get("tape") or {}
        trace_id = uuid.uuid5(uuid.NAMESPACE_OID, run_id).hex
        root_span_id = uuid.uuid5(uuid.NAMESPACE_OID, f"{run_id}:root").hex[:16]
        start_ns = int(run["created_at"]) * 1_000_000_000
        end_ns = start_ns + max(1, int(run["elapsed_ms"])) * 1_000_000

        spans: list[dict[str, Any]] = [
            {
                "trace_id": trace_id,
                "span_id": root_span_id,
                "parent_span_id": None,
                "name": "invoke_agent",
                "kind": "SPAN_KIND_INTERNAL",
                "start_time_unix_nano": start_ns,
                "end_time_unix_nano": end_ns,
                "status": {"code": "STATUS_CODE_OK" if run["status"] == "completed" else "STATUS_CODE_ERROR"},
                "attributes": {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.request.model": run["model_used"],
                    "gen_ai.usage.total_tokens": run["total_tokens"],
                    "nanoharness.run_id": run_id,
                    "nanoharness.cache_hit_rate": run["cache_hit_rate"],
                    "nanoharness.estimated_cost_usd": run["estimated_cost_usd"],
                    "nanoharness.grounded": run["grounded"],
                },
            }
        ]

        subagent_span_ids: dict[str, str] = {}
        for idx, tr in enumerate(tape.get("tool_traces") or []):
            t_span = uuid.uuid5(uuid.NAMESPACE_OID, f"{run_id}:tool:{idx}").hex[:16]
            agent_role = str(tr.get("agent") or "main")
            parent_key = str(tr.get("parent_span_key") or "")
            if agent_role == "subagent" and parent_key and parent_key in subagent_span_ids:
                parent_id = subagent_span_ids[parent_key]
            else:
                parent_id = root_span_id

            if tr.get("tool") == "delegate_subagent" and parent_key:
                subagent_span_ids[parent_key] = t_span
                op_name = "invoke_subagent"
            else:
                op_name = "execute_tool"

            t_start = int(tr.get("started_at_ns") or 0)
            t_end = int(tr.get("ended_at_ns") or 0)
            if t_start <= 0:
                t_start = start_ns + (idx + 1) * 1_000_000
                dur_ms = float(tr.get("duration_ms") or 1.0)
                t_end = t_start + max(1, int(dur_ms * 1_000_000))
            elif t_end < t_start:
                t_end = t_start + 1_000_000

            spans.append(
                {
                    "trace_id": trace_id,
                    "span_id": t_span,
                    "parent_span_id": parent_id,
                    "name": f"{op_name} {tr.get('tool', 'unknown')}",
                    "kind": "SPAN_KIND_INTERNAL",
                    "start_time_unix_nano": t_start,
                    "end_time_unix_nano": t_end,
                    "status": {"code": "STATUS_CODE_ERROR" if tr.get("blocked") else "STATUS_CODE_OK"},
                    "attributes": {
                        "gen_ai.operation.name": op_name,
                        "gen_ai.tool.name": str(tr.get("tool") or ""),
                        "nanoharness.tool.tier": str(tr.get("tier") or ""),
                        "nanoharness.tool.blocked": bool(tr.get("blocked", False)),
                        "nanoharness.tool.parent_agent": agent_role,
                    },
                }
            )

        return {
            "schema_url": "https://opentelemetry.io/schemas/1.28.0",
            "resource": {"service.name": "nanoharness"},
            "trace_id": trace_id,
            "spans": spans,
        }

    def push_otel_otlp(
        self,
        run_id: str,
        *,
        endpoint: str = "http://127.0.0.1:4318/v1/traces",
        headers: dict[str, str] | None = None,
        timeout: float = 5.0,
        background: bool = False,
    ) -> dict[str, Any]:
        """Post spans synchronously or return queue acceptance before network delivery."""
        exported = self.export_otel_spans(run_id)
        otlp_payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": k, "value": {"stringValue": str(v)}}
                            for k, v in exported["resource"].items()
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "nanoharness", "version": __version__},
                            "spans": [
                                {
                                    "traceId": sp["trace_id"],
                                    "spanId": sp["span_id"],
                                    **({"parentSpanId": sp["parent_span_id"]} if sp["parent_span_id"] else {}),
                                    "name": sp["name"],
                                    "startTimeUnixNano": str(sp["start_time_unix_nano"]),
                                    "endTimeUnixNano": str(sp["end_time_unix_nano"]),
                                    "attributes": [
                                        {"key": ak, "value": {"stringValue": str(av)}}
                                        for ak, av in sp["attributes"].items()
                                    ],
                                }
                                for sp in exported["spans"]
                            ],
                        }
                    ],
                }
            ]
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(otlp_payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", **(headers or {})},
            method="POST",
        )
        with self._transport_lock:
            self._store()
            if self._transport is None:
                self._transport = _OTLPTransport()
                self._transport_finalizer = weakref.finalize(self, self._transport.close)
            transport = self._transport
        dispatch = transport.enqueue if background else transport.send
        return dispatch(req, timeout, len(exported["spans"]))
