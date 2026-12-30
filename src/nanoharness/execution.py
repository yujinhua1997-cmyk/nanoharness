"""Bounded, reusable execution for NanoAgent tool batches."""
from __future__ import annotations

import threading
import time
import weakref
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ToolContext:
    """A cooperative stop signal and monotonic deadline shared by a tool batch."""
    deadline: float | None
    cancel_event: threading.Event

    def cancelled(self) -> bool:
        """Check both the explicit stop signal and the deadline."""
        return self.cancel_event.is_set() or (
            self.deadline is not None and time.monotonic() >= self.deadline
        )

    def remaining(self) -> float | None:
        """Return the remaining seconds, or None for an unlimited batch."""
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())


_context: ContextVar[ToolContext | None] = ContextVar("nanoharness_tool", default=None)


def current_tool_context() -> ToolContext | None:
    """Return the active tool's context, or None outside the executor."""
    return _context.get()


@dataclass(frozen=True)
class ToolFailure:
    """Report why a tool could not finish within its execution constraints."""
    code: str
    error: str


class _NestedExecutionError(RuntimeError):
    """Signal a forbidden recursive submission to the same pool."""


class ToolExecutor:
    """Bound running plus pending work across concurrent requests and optional shared agents."""

    def __init__(self, max_workers: int = 4, max_queue: int = 128) -> None:
        """Reserve bounded capacity and defer worker creation until first use."""
        if max_workers < 1 or max_queue < 0:
            raise ValueError("Invalid worker or queue size")
        self._workers = max_workers
        self._capacity = max_workers + max_queue
        self._lock = threading.Condition(threading.RLock())
        self._pool: ThreadPoolExecutor | None = None
        self._worker = threading.local()
        self._inflight = 0
        self._stuck: set[Future] = set()
        self._closed = False

    @property
    def inflight(self) -> int:
        """Count queued and running tasks, including late completions."""
        with self._lock:
            return self._inflight

    def _release(self, future: Future) -> None:
        """Restore capacity after completion, cancellation or failure."""
        with self._lock:
            self._stuck.discard(future)
            self._inflight -= 1
            self._lock.notify()

    def _submit(
        self, fn: Callable, item: Any, ctx: ToolContext, wait_for_slot: bool
    ) -> Future | None:
        """Throttle healthy bursts at the caller, never enqueue beyond the configured bound."""
        with self._lock:
            while self._inflight >= self._capacity and not self._closed:
                if not wait_for_slot or self._stuck or ctx.cancelled() or ctx.deadline is None:
                    return None
                self._lock.wait(ctx.remaining())
            if ctx.cancelled():
                return None
            if self._closed:
                raise RuntimeError("Tool executor is closed")
            if self._inflight >= self._capacity or len(self._stuck) >= self._workers:
                return None
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="nanoharness")
                self._finalizer = weakref.finalize(
                    self, self._pool.shutdown, wait=False, cancel_futures=True
                )
            future = self._pool.submit(fn, item)
            self._inflight += 1
            future.add_done_callback(self._release)
            return future

    @staticmethod
    def _safe_result(future: Future, default_code: str = "execution_error") -> Any:
        """Isolate tool failures while preserving the recursive submission guard."""
        try:
            return future.result()
        except _NestedExecutionError:
            raise
        except Exception as exc:
            return ToolFailure(default_code, f"Tool execution raised unexpected error: {exc}")

    def run(
        self, fn: Callable[[Any], Any], items: list[Any], timeout: float | None,
        *, max_parallel: int | None = None, wait_for_slot: bool = False,
    ) -> list[Any]:
        """Charge queueing and execution to a single deadline. Preserve submission order."""
        if getattr(self._worker, "active", False):
            raise _NestedExecutionError("Nested calls to the same ToolExecutor would risk deadlock")
        ctx = ToolContext(None if timeout is None else time.monotonic() + timeout, threading.Event())
        queued = ToolFailure("queue_timeout", "Tool timed out before starting.")
        expired = ToolFailure("execution_timeout", "Tool timed out while running. Outcome unknown.")
        busy = ToolFailure("overloaded", "Tool executor pool saturated (backpressure).")
        futures: dict[Future, int] = {}
        results: list[Any] = [queued] * len(items)

        def invoke(item: Any) -> Any:
            """Run one item under a scoped cooperative cancellation signal."""
            if ctx.cancelled():
                return queued
            token = _context.set(ctx)
            self._worker.active = True
            try:
                value = fn(item)
                return expired if ctx.cancelled() else value
            finally:
                self._worker.active = False
                _context.reset(token)

        width = max(1, max_parallel or len(items))
        index = 0
        while index < len(items) or futures:
            while index < len(items) and len(futures) < width and not ctx.cancelled():
                future = self._submit(invoke, items[index], ctx, wait_for_slot)
                if future is None:
                    results[index] = queued if ctx.cancelled() else busy
                else:
                    futures[future] = index
                index += 1
            if not futures:
                break
            done, _ = wait(futures, timeout=ctx.remaining(), return_when=FIRST_COMPLETED)
            if not done:
                ctx.cancel_event.set()
                for future, pos in futures.items():
                    if future.done():
                        results[pos] = self._safe_result(future)
                    elif future.cancel():
                        # The completion callback returns the slot exactly once.
                        results[pos] = queued
                    else:
                        with self._lock:
                            if future.running():
                                self._stuck.add(future)
                                self._lock.notify_all()
                                results[pos] = expired
                            elif future.done():
                                results[pos] = self._safe_result(future)
                break
            for future in done:
                results[futures.pop(future)] = self._safe_result(future)
        return results

    def close(self) -> None:
        """Stop accepting work and drain workers outside the accounting lock."""
        with self._lock:
            self._closed = True
            self._lock.notify_all()
            pool = self._pool
            if pool is not None:
                self._finalizer.detach()
        if pool is not None:
            pool.shutdown(wait=True)

    def __enter__(self) -> ToolExecutor:
        """Return this executor for scoped use."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the executor on scope exit."""
        self.close()
