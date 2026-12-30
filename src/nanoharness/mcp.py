"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from typing import Any, Callable, TextIO

from nanoharness._version import __version__
from nanoharness.harness.hooks import HookManager
from nanoharness.harness.permissions import PermissionGateway, ToolRiskTier
from nanoharness.skills import SkillRegistry
from nanoharness.tools import ToolRegistry


class MCPServer:
    """Exposes any `ToolRegistry` and `SkillRegistry` as a standard MCP JSON-RPC 2.0 server."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        *,
        tools: ToolRegistry,
        server_name: str = "nanoharness-mcp",
        server_version: str = __version__,
        skills: SkillRegistry | None = None,
        permissions: PermissionGateway | None = None,
        hooks: HookManager | None = None,
    ) -> None:
        """Initialize the MCP server with permission and hook enforcement."""
        self.tools = tools
        self.server_name = server_name
        self.server_version = server_version
        self.skills = skills
        self.permissions = permissions or PermissionGateway(
            max_allowed_tier=ToolRiskTier.L2_EXTERNAL_SIDE_EFFECT,
            tier_map=tools.tier_map(),
        )
        self.hooks = hooks or HookManager()

    def _list_mcp_tools(self) -> list[dict[str, Any]]:
        """Assemble MCP `tools/list` payload including optional `load_skill`."""
        items = self.tools.to_mcp_tools()
        if self.skills is not None and self.skills.list_metadata() and self.tools.get("load_skill") is None:
            items.append(
                {
                    "name": "load_skill",
                    "description": "Load full SOP instructions for a skill on demand (Progressive Disclosure).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"skill_name": {"type": "string"}},
                        "required": ["skill_name"],
                    },
                }
            )
        return items

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a single JSON-RPC 2.0 request dict and return the response dict (or None for notifications)."""
        req_id = request.get("id")
        method = str(request.get("method") or "")
        params = request.get("params") if isinstance(request.get("params"), dict) else {}

        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "serverInfo": {"name": self.server_name, "version": self.server_version},
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self._list_mcp_tools()}
            elif method == "tools/call":
                name = str(params.get("name") or "")
                args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
                builtin = name == "load_skill" and self.skills is not None and self.tools.get(name) is None
                perm = (self.permissions.check(name, registered_tier=ToolRiskTier.L0_READ_ONLY)
                        if builtin else self.tools.authorize(name, self.permissions))
                if not perm.allowed:
                    result = {"isError": True, "content": [{"type": "text", "text": perm.reason}]}
                else:
                    pre = self.hooks.run_pre_tool(name, args)
                    if not pre.allowed:
                        result = {"isError": True, "content": [{"type": "text", "text": pre.reason}]}
                    else:
                        if builtin and self.skills is not None:
                            raw_out = self.skills.load_skill(str(pre.sanitized_args.get("skill_name") or ""))
                        else:
                            raw_out = self.tools.execute(name, pre.sanitized_args)
                        safe_text, _ = self.hooks.run_post_tool(name, raw_out)
                        result = {
                            "isError": isinstance(raw_out, dict) and "error" in raw_out,
                            "content": [{"type": "text", "text": safe_text}],
                        }
            elif method == "resources/list":
                resources = []
                if self.skills is not None:
                    for meta in self.skills.list_metadata():
                        resources.append(
                            {
                                "uri": f"skill://{meta['name']}",
                                "name": meta["name"],
                                "description": meta["description"],
                                "mimeType": "text/markdown",
                            }
                        )
                result = {"resources": resources}
            elif method == "resources/read":
                uri = str(params.get("uri") or "")
                if uri.startswith("skill://") and self.skills is not None:
                    sname = uri.removeprefix("skill://")
                    loaded = self.skills.load_skill(sname)
                    if "error" in loaded:
                        raise ValueError(loaded["error"])
                    result = {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "text/markdown",
                                "text": loaded["instructions"],
                            }
                        ]
                    }
                else:
                    raise ValueError(f"Unsupported resource URI: {uri}")
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        """Run a newline-delimited JSON-RPC 2.0 MCP loop over stdin/stdout."""
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for line in inp:
            text = line.strip()
            if not text:
                continue
            try:
                req = json.loads(text)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                out.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()


class MCPClient:
    """Zero-dependency MCP JSON-RPC 2.0 client (stdio subprocess or in-process transport).

    Discovers remote MCP tools via `tools/list` and registers them into a `ToolRegistry`
    with explicit `ToolRiskTier` assignments so external MCP tools automatically inherit
    NanoHarness's `PermissionGateway`, `HookManager`, and `BudgetGuard`.
    """

    def __init__(
        self,
        *,
        command: list[str] | None = None,
        env: dict[str, str] | None = None,
        in_memory_server: MCPServer | None = None,
        client_name: str = "nanoharness-client",
        client_version: str = __version__,
        timeout: float = 15.0,
    ) -> None:
        """Initialize a thread-safe MCP client with configurable RPC timeout."""
        if command is None and in_memory_server is None:
            raise ValueError("Provide either `command` (stdio MCP server) or `in_memory_server`.")
        self.command = list(command) if command is not None else None
        self.env = env
        self._in_memory = in_memory_server
        self.client_name = client_name
        self.client_version = client_version
        self.timeout = max(0.05, float(timeout))
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._write_lock = threading.RLock()
        self._pending_lock = threading.RLock()
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._next_id = 0
        self._initialized = False

    def __enter__(self) -> "MCPClient":
        """Open connection and perform MCP `initialize` handshake."""
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Close subprocess transport cleanly."""
        self.close()

    def _stdout_reader_loop(self, proc: subprocess.Popen[str]) -> None:
        """Background daemon reader that demultiplexes JSON-RPC responses by `id` safely."""
        if proc.stdout is None:
            return
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                # Ignore stray non-JSON debug logs emitted by noisy MCP servers
                continue
            if not isinstance(msg, dict) or "id" not in msg:
                continue
            req_id = msg.get("id")
            with self._pending_lock:
                waiter = self._pending.get(req_id) if isinstance(req_id, int) else None
            if waiter is not None:
                waiter.put(msg)

        # Wake any waiting callers if stdout closes unexpectedly
        with self._pending_lock:
            for waiter in list(self._pending.values()):
                waiter.put({"error": {"code": -32001, "message": "MCP server closed stdout unexpectedly."}})

    def connect(self) -> dict[str, Any]:
        """Spawn stdio process (if configured), start reader thread, and run `initialize`."""
        with self._write_lock:
            if self.command is not None and self._proc is None:
                self._proc = subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    env=self.env,
                )
                self._reader_thread = threading.Thread(
                    target=self._stdout_reader_loop,
                    args=(self._proc,),
                    name="nanoharness-mcp-reader",
                    daemon=True,
                )
                self._reader_thread.start()
        if not self._initialized:
            res = self._rpc(
                "initialize",
                {
                    "protocolVersion": MCPServer.PROTOCOL_VERSION,
                    "clientInfo": {"name": self.client_name, "version": self.client_version},
                    "capabilities": {},
                },
            )
            self._initialized = True
            return res
        return {}

    def close(self) -> None:
        """Terminate the stdio subprocess, close all pipes, and unblock any pending waiters."""
        reader: threading.Thread | None = None
        with self._write_lock:
            proc = self._proc
            reader = self._reader_thread
            self._proc = None
            self._reader_thread = None
            self._initialized = False
            if proc is not None:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.terminate()
                    proc.wait(timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
                if reader is not None and reader.is_alive():
                    reader.join(timeout=1.0)
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
        with self._pending_lock:
            self._pending.clear()

    def _rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send one thread-safe JSON-RPC 2.0 request with timeout enforcement."""
        eff_timeout = self.timeout if timeout is None else max(0.05, float(timeout))
        with self._pending_lock:
            self._next_id += 1
            req_id = self._next_id
            waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[req_id] = waiter

        req = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        try:
            if self._in_memory is not None:
                with self._write_lock:
                    resp = self._in_memory.handle_request(req)
            else:
                with self._write_lock:
                    if self._proc is None or self._proc.stdin is None:
                        raise RuntimeError("MCPClient stdio process is not connected.")
                    self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                    self._proc.stdin.flush()
                try:
                    resp = waiter.get(timeout=eff_timeout)
                except queue.Empty as exc:
                    raise TimeoutError(
                        f"MCP request '{method}' (id={req_id}) timed out after {eff_timeout:.2f}s."
                    ) from exc
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if not isinstance(resp, dict):
            raise RuntimeError(f"Unexpected MCP response for '{method}': {resp!r}")
        if "error" in resp:
            err = resp["error"]
            raise RuntimeError(f"MCP error ({err.get('code')}): {err.get('message')}")
        return dict(resp.get("result") or {})

    def list_tools(self) -> list[dict[str, Any]]:
        """Discover remote tools exposed by the connected MCP server."""
        if not self._initialized:
            self.connect()
        res = self._rpc("tools/list")
        return list(res.get("tools") or [])

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a remote MCP tool and normalize its text/JSON result."""
        if not self._initialized:
            self.connect()
        res = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        content = res.get("content") or []
        texts = [str(c.get("text") or "") for c in content if isinstance(c, dict)]
        joined = "\n".join(t for t in texts if t)
        if res.get("isError"):
            return {"error": joined or f"Remote MCP tool '{name}' returned error."}
        try:
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
        except Exception:
            return {"result": joined}

    def register_into(
        self,
        registry: ToolRegistry,
        *,
        prefix: str = "",
        default_tier: ToolRiskTier = ToolRiskTier.L2_EXTERNAL_SIDE_EFFECT,
        tier_overrides: dict[str, ToolRiskTier] | None = None,
    ) -> list[str]:
        """Discover all remote MCP tools and register them into `registry` under NanoHarness tiers."""
        overrides = dict(tier_overrides or {})
        registered: list[str] = []
        for item in self.list_tools():
            remote_name = str(item.get("name") or "").strip()
            if not remote_name:
                continue
            local_name = f"{prefix}{remote_name}" if prefix else remote_name
            tier = overrides.get(remote_name, overrides.get(local_name, default_tier))
            desc = str(item.get("description") or f"MCP remote tool '{remote_name}'")
            schema = item.get("inputSchema") if isinstance(item.get("inputSchema"), dict) else {
                "type": "object",
                "properties": {},
            }

            def _make_proxy(target: str) -> Callable[..., dict[str, Any]]:
                """Build a closure proxying keyword arguments to a specific remote MCP tool."""

                def _proxy(**kwargs: Any) -> dict[str, Any]:
                    """Forward tool invocation to the connected MCP server."""
                    return self.call_tool(target, kwargs)

                return _proxy

            registry.register(
                _make_proxy(remote_name),
                name=local_name,
                description=desc,
                tier=tier,
                parameters=schema,
                tags=["mcp"],
            )
            registered.append(local_name)
        return registered
