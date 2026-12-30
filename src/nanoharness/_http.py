"""Bounded HTTP/1.1 connection reuse for model clients and telemetry."""
from __future__ import annotations

import http.client
import io
import os
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Iterator
from urllib.parse import urlsplit


class LLMRequestError(RuntimeError):
    """Raised when an upstream LLM HTTP request fails after retries."""


class _IdleBuckets(OrderedDict[str, list[http.client.HTTPConnection]]):
    """Group idle sockets by origin in least recently used order."""

    def empty(self) -> bool:
        """Report whether any idle connections remain."""
        return not self


class _KeepAlivePool:
    """Bound concurrent HTTP/1.1 leases and reuse the most recently idle socket first."""

    def __init__(self, size: int) -> None:
        """Create a lazy pool with a fixed upper bound on live connections."""
        if size < 1:
            raise ValueError("pool_size must be positive")
        self._idle = _IdleBuckets()
        self._size = size
        self._live = 0
        self._slots = threading.BoundedSemaphore(size)
        self._lock = threading.RLock()
        self._closed = False

    def close(self) -> None:
        """Close idle sockets immediately and discard active sockets when returned."""
        with self._lock:
            self._closed = True
            for bucket in self._idle.values():
                for conn in bucket:
                    conn.close()
                    self._live -= 1
            self._idle.clear()

    def _checkout(self, origin: str) -> http.client.HTTPConnection | None:
        """Under the pool lock, reuse a socket or reserve capacity for a new one."""
        if self._closed:
            raise LLMRequestError("HTTP client is closed")
        if bucket := self._idle.get(origin):
            conn = bucket.pop()
            if bucket:
                self._idle.move_to_end(origin)
            else:
                del self._idle[origin]
            return conn
        if self._live == self._size:
            # Acquiring a slot guarantees at least one idle socket at capacity.
            oldest = next(iter(self._idle))
            bucket = self._idle[oldest]
            bucket.pop(0).close()
            if not bucket:
                del self._idle[oldest]
        else:
            self._live += 1
        return None

    @contextmanager
    def request(self, req: urllib.request.Request, timeout: float) -> Iterator[Any]:
        """Lease a connection for the response lifetime and retry one stale idle socket."""
        with self._lock:
            if self._closed:
                raise LLMRequestError("HTTP client is closed")
        url = urlsplit(req.full_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise LLMRequestError("Expected an HTTP or HTTPS endpoint")
        proxy = f"{url.scheme}_proxy"
        if any(os.environ.get(key) for key in (proxy, proxy.upper(), "all_proxy", "ALL_PROXY")) \
                and not urllib.request.proxy_bypass(url.hostname):
            with urllib.request.urlopen(req, timeout=timeout) as response:
                yield response
            return

        origin = f"{url.scheme}://{url.netloc}"
        path = (url.path or "/") + ("?" + url.query if url.query else "")
        headers = dict(req.header_items())
        headers["Connection"] = "keep-alive"
        if not self._slots.acquire(timeout=timeout):
            raise TimeoutError("HTTP pool checkout timed out")
        conn = None
        leased = False
        reusable = False
        try:
            with self._lock:
                conn = self._checkout(origin)
                leased = True
            for attempt in range(2):
                reused = conn is not None
                if conn is None:
                    factory = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
                    conn = factory(url.hostname, url.port, timeout=timeout)
                elif conn.sock is not None:
                    # OTLP callers may choose different deadlines on each lease.
                    conn.timeout = timeout
                    conn.sock.settimeout(timeout)
                try:
                    conn.request(req.get_method(), path, body=req.data, headers=headers)
                    response = conn.getresponse()
                    break
                except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                    if not reused or attempt:
                        raise
                    conn.close()
                    conn = None
            with response:
                if response.status >= 400:
                    body = response.read(400)
                    raise urllib.error.HTTPError(req.full_url, response.status, response.reason,
                                                 response.headers, io.BytesIO(body))
                yield response
                # Check before __exit__ closes the response. Partial SSE reads must not be reused.
                reusable = response.isclosed() and not response.will_close and conn.sock is not None
        finally:
            try:
                if leased:
                    with self._lock:
                        if reusable and not self._closed and conn is not None:
                            self._idle.setdefault(origin, []).append(conn)
                            self._idle.move_to_end(origin)
                        else:
                            self._live -= 1
                            if conn is not None:
                                conn.close()
            finally:
                self._slots.release()
