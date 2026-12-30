# NanoHarness

**Minimalist, zero-dependency, flexible Python Agent runtime & harness.**

[中文文档 (README_CN.md)](./README_CN.md)

NanoHarness is a lightweight micro-kernel for building reliable AI Agents in Python — with **`dependencies = []`** (pure Python 3.11+ standard library + WAL SQLite). No opaque chains, no vendor lock-in, no business clutter: pick only the primitives you need or run the full `NanoAgent` / `UserWorkspace` out of the box.

```mermaid
flowchart LR
    U[User / App] --> R[ModelRouter<br/>Fast / Reasoner + Fallback]
    R --> A[NanoAgent ReAct Loop<br/>Static System Prefix + ToolExecutor]
    A <--> M[SQLiteMemoryStore<br/>3-Layer + FTS5/CJK/Vector RRF + RetrievalBackend]
    A --> P[PermissionGateway<br/>L0-L3 Fail-Closed Sandbox]
    P -->|L3 Confirm| HITL[Signed PendingAction<br/>HMAC + TTL + Anti-Replay]
    P -->|Allowed| H1[PreToolUse Hooks<br/>Memory-Poisoning Guard]
    H1 --> T[ToolRegistry / Skills / L0 Subagent / MCPClient]
    T --> H2[PostToolUse Hooks<br/>Preview-First Sanitizer + Bounded Artifacts]
    H2 --> B[BudgetGuard & QuotaTracker<br/>KV-Cache Cost + Doom-Loop Breaker]
    B --> V[RuntimeVerifier<br/>Secrets + Bisect Numbers + Pattern + LLM Judge]
    V --> F[FlightRecorder + RunBackend<br/>Offline Replay + OTel 1.28.0 / Async OTLP]
```

---

## Why NanoHarness?

- **Zero Core Dependencies (`dependencies = []`)**: Pure Python stdlib + thread-local WAL SQLite (optional `nanoharness[duckdb]` extra for vectorized DuckDB retrieval & run analytics). Works with any OpenAI-compatible API (OpenAI, DeepSeek, Qwen, vLLM, Ollama) over a built-in HTTP/1.1 Keep-Alive connection pool.
- **Simple & Flexible (Library, not Lock-in Framework)**: Use `NanoAgent` or multi-tenant `UserWorkspace` end-to-end, or import any single primitive (`ToolRegistry`, `PermissionGateway`, `ToolExecutor`, `HookManager`, `RuntimeVerifier`, `SQLiteMemoryStore`, `DurableWorkflow`, `MCPClient`/`MCPServer`) standalone.
- **Production Guardrails Out of the Box**:
  - **L0–L3 Tool Permissions** with HMAC-signed, expiring, one-time-use SQLite-persisted L3 human approval.
  - **Bounded `ToolExecutor`**: Cooperative cancellation (`ToolContext`), per-batch deadline, queued-task cancellation, backpressure under timeout storms, and `tool_outcome_unknown` safety stop on timed-out write tools.
  - **Prompt-Injection Defense**: Plain, zero-width Unicode, and Base64 obfuscation sanitization + `<untrusted_tool_data>` isolation + preview-first bounded disk artifact offloading.
  - **Pluggable Grounding Verifier**: `SecretLeakGuard` (with hard fail-safe redaction), O(M log N) `NumericGroundingGuard`, exact-token `PatternGroundingGuard`, and optional second-tier `LLMJudgeVerifier`.
  - **KV-Cache Friendly Context**: Single static `system` prefix + `<context_reminder>` + CJK-aware rolling compaction.
  - **Typed Inputs & Outputs**: Nested `dataclass`/`TypedDict` tool validation/coercion + `run(..., response_model=MyDataclass)` recursive hydration.
  - **Durable Workflows**: SQLite checkpoints, `ctx.step_once()` at-most-once side-effect idempotency, HITL pause/resume with TTL, and bounded wave concurrency.
  - **Bidirectional MCP & OTel 1.28.0**: Expose tools via `MCPServer`, safely wrap external stdio MCP servers via thread-safe `MCPClient`, replay trajectories at zero token cost, and push spans synchronously or asynchronously via `push_otel_otlp(..., background=True)`.

---

## Measured Performance (v0.6.0, Pure Python Stdlib)

| Benchmark | Measured Result |
| :--- | :--- |
| Cold import / RSS memory | **50.8 ms** / **29.7 MB** |
| `NanoAgent.run()` overhead (`:memory:` / File WAL) | **5,170 QPS** (P50 `0.18 ms`) / **3,780 QPS** (P50 `0.24 ms`) |
| Single-file WAL concurrency (4 / 8 / 16 threads, 0 errors) | **3,134** / **3,205** / **2,937 QPS** |
| `DurableWorkflow` + `step_once` (File WAL) | **6,425+ QPS** (P50 `0.10 ms`) |
| 3-layer memory search (5,000 / 20,000 rows) | P50 **`0.62 ms`** / **`0.83 ms`** |
| `HookManager` large payload sanitization (200 KB) | P50 **`0.61 ms`** |
| `OpenAICompatibleClient` Keep-Alive (50 consecutive calls) | **1 TCP connection** (98% reuse) |

---

## 15-Line Quickstart

```python
from nanoharness import NanoAgent, OpenAICompatibleClient, ToolRegistry, ToolRiskTier

tools = ToolRegistry()

@tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
def get_item(item_id: str) -> dict:
    return {"item_id": item_id, "price": 49.5, "status": "ready"}

@tools.tool(tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
def delete_item(item_id: str) -> dict:
    return {"deleted": item_id}

with OpenAICompatibleClient(api_key="sk-...", base_url="https://api.openai.com/v1") as llm:
    with NanoAgent(llm=llm, tools=tools) as agent:
        res = agent.run("Inspect item-42 and prepare deletion.")
        print(res.reply, res.pending_actions)  # L3 tool waits for signed one-time human approval
```

### Run the Included Examples

**1. Connect a Real LLM (OpenAI / DeepSeek / Local Ollama or vLLM):**

```bash
# OpenAI
OPENAI_API_KEY=sk-... PYTHONPATH=src python3 examples/quickstart_agent.py

# DeepSeek
DEEPSEEK_API_KEY=sk-... PYTHONPATH=src python3 examples/quickstart_agent.py

# Local Ollama / vLLM (no cloud key needed)
OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_MODEL=llama3.1 PYTHONPATH=src python3 examples/quickstart_agent.py
```

**2. Offline Guardrails & Workflow Sandbox (uses built-in `ScriptedMockLLM`):**

If no API key or `OPENAI_BASE_URL` is set, `quickstart_agent.py` automatically falls back to `ScriptedMockLLM` so you can verify permissions, prompt-injection sanitization, grounding self-correction, and OTel replay locally with zero token spend:

```bash
PYTHONPATH=src python3 examples/quickstart_agent.py
PYTHONPATH=src python3 examples/durable_workflow.py
```

---

## Module Overview

| Module | Purpose |
| :--- | :--- |
| `nanoharness.llm` | `OpenAICompatibleClient` (Keep-Alive pool, `NO_PROXY`, SSE `chat_stream`, KV-cache parsing, `o1`/`o3` & `deepseek-reasoner` support) + `ScriptedMockLLM` |
| `nanoharness.tools` | Declarative `@tool(tier=...)`, nested `dataclass`/`TypedDict` JSON Schema inference, strict argument validation & coercion |
| `nanoharness.agent` | `NanoAgent`, `run_stream()`, `response_model` recursive hydration, signed one-time L3 approval |
| `nanoharness.execution` | `ToolExecutor` & `ToolContext` (bounded reusable worker pool, cooperative cancel, backpressure, write-timeout protection) |
| `nanoharness.harness` | `PermissionGateway`, `BudgetGuard`, `QuotaTracker`, `HookManager`, `RuntimeVerifier`, `FlightRecorder` (offline replay + OTel 1.28.0 + async OTLP push) |
| `nanoharness.memory` | `SQLiteMemoryStore` (shared-path WAL lock, 3-layer memory, two-stage FTS5/CJK + binary `BLOB` `embedding_fn` RRF, conflict resolution, persistent L3 proposals) |
| `nanoharness.retrieval` | `RetrievalBackend` Protocol & optional `DuckDBRetrieval` vectorized index |
| `nanoharness.persistence` | `RunBackend` Protocol, `SQLiteRunBackend`, & optional `DuckDBRunBackend` |
| `nanoharness.workspace` | `UserWorkspace` isolated per-principal agent, registry, stores, and artifacts |
| `nanoharness.router` | `ModelRouter` (adaptive fast vs. reasoner routing, lookup guard, error fallback) |
| `nanoharness.skills` | `SkillRegistry` (`SKILL.md` progressive disclosure catalog + on-demand SOP loading) |
| `nanoharness.subagent` | `SubagentRunner` (isolated L0 read-only ReAct subagent, recursion-blocked, nested OTel spans) |
| `nanoharness.workflow` | `DurableWorkflow` (SQLite checkpoints, `WorkflowContext.step_once()` idempotency, HITL TTL, bounded fan-out) |
| `nanoharness.mcp` | Bidirectional zero-dependency stdio `MCPServer` & thread-safe timeout-protected `MCPClient` |
| `nanoharness.evals` | `TrajectoryEval` CI assertion runner |

---

## Development & Tests

```bash
pip install -e .
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](./LICENSE).
