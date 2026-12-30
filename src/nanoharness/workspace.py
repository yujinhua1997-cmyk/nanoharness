"""Bind one authenticated application identity to an isolated set of runtime resources."""
from __future__ import annotations

import hashlib
from contextlib import AbstractContextManager, ExitStack
from pathlib import Path
from typing import Any, Callable

from nanoharness.agent import NanoAgent
from nanoharness.harness.hooks import HookManager
from nanoharness.harness.recorder import FlightRecorder
from nanoharness.llm import LLMProvider
from nanoharness.memory import SQLiteMemoryStore
from nanoharness.persistence import RunBackend
from nanoharness.retrieval import RetrievalBackend
from nanoharness.tools import ToolRegistry
from nanoharness.workflow import SQLiteCheckpointStore


class UserWorkspace:
    """One agent and registry per principal. Supply the ID from trusted authentication."""

    def __init__(
        self, root: str | Path, user_id: str, *, llm: LLMProvider,
        embedding_fn: Callable[[str], list[float]] | None = None,
        retrieval_backend: RetrievalBackend | None = None,
        run_backend_factory: Callable[[Path], AbstractContextManager[RunBackend]] | None = None,
        retrieval_mode: str = "vector", candidate_limit: int = 250, max_vector_scan: int = 2000,
        retrieval_fallback: bool = True, synchronous: str = "NORMAL", **agent_options: Any,
    ) -> None:
        """Create an isolated set of stores and an agent for a trusted principal."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("A non-empty authenticated user ID is required")
        if {"tools", "memory", "recorder", "hooks", "tool_executor"} & agent_options.keys():
            raise ValueError("Workspace owns its registry, stores, hooks and tool executor")
        base = Path(root).resolve()
        directory = base / hashlib.sha256(user_id.encode("utf-8")).hexdigest()
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if directory.is_symlink():
            raise ValueError("Workspace directory must not be a symlink")
        self.directory = directory
        self.tools = ToolRegistry()
        self.hooks = HookManager(artifacts_dir=directory / "artifacts")
        with ExitStack() as resources:
            self.memory = resources.enter_context(SQLiteMemoryStore(
                directory / "memory.db", embedding_fn=embedding_fn, retrieval_backend=retrieval_backend,
                retrieval_mode=retrieval_mode, candidate_limit=candidate_limit, max_vector_scan=max_vector_scan,
                retrieval_fallback=retrieval_fallback, synchronous=synchronous,
            ))
            if run_backend_factory is None:
                recorder = FlightRecorder(directory / "runs.db", synchronous=synchronous)
            else:
                backend = resources.enter_context(run_backend_factory(directory))
                if backend is None:
                    raise ValueError("run_backend_factory must provide a tenant-specific backend")
                recorder = FlightRecorder(backend=backend)
            self.recorder = resources.enter_context(recorder)
            self.checkpoints = resources.enter_context(SQLiteCheckpointStore(directory / "workflow.db", synchronous=synchronous))
            self.agent = resources.enter_context(NanoAgent(
                llm=llm, tools=self.tools, memory=self.memory, recorder=self.recorder,
                hooks=self.hooks, **agent_options,
            ))
            self._resources = resources.pop_all()

    def close(self) -> None:
        """Drain the agent before releasing its stores. The caller owns the retrieval backend."""
        self._resources.close()

    def __enter__(self) -> UserWorkspace:
        """Return this scoped workspace."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the agent and stores in dependency order."""
        self.close()
