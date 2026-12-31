<div align="center">

# NanoHarness

**The zero-dependency, security-first Python Agent Runtime & Harness.**

[![CI](https://github.com/yujinhua1997-cmyk/nanoharness/actions/workflows/ci.yml/badge.svg)](https://github.com/yujinhua1997-cmyk/nanoharness/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](./pyproject.toml)
[![Version](https://img.shields.io/badge/version-0.6.0-informational.svg)](./CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

[Why NanoHarness](#why-nanoharness) · [Quickstart](#quickstart) · [Benchmarks](#measured-benchmarks) · [Comparison](#framework-comparison) · [Architecture](#architecture) · [Limitations & Trade-offs](#honest-limitations--non-goals) · [中文文档](./README_CN.md)

</div>

---

Most Agent frameworks optimize for **5-minute demos**, then break in production on runaway loops, prompt injections, silent hallucinations, broken KV-cache prefixes, duplicate side effects after human-in-the-loop (HITL) resumes, and heavy dependency trees.

**NanoHarness** takes the opposite approach: a minimalist, **zero-dependency (`dependencies = []`)** Python micro-kernel that gives you the **production guardrails and runtime primitives** that actually matter—usable either as a complete agent runtime or as standalone, composable libraries.

---

## Why NanoHarness?

1. **Zero Core Dependencies (`dependencies = []`)**
   Pure Python 3.11+ standard library + WAL SQLite. **50.8 ms** cold import, **29.7 MB** RSS, **0.24 ms** framework overhead. Works with any OpenAI-compatible API (OpenAI, DeepSeek, Qwen, vLLM, Ollama) over a built-in HTTP/1.1 Keep-Alive connection pool.
2. **Security & Verification Built Into the Core**
   - **L0–L3 Fail-Closed Permissions** (`PermissionGateway`) with **HMAC-SHA256 signed, expiring, one-time SQLite-persisted L3 approvals** (tamper-proof & replay-proof across server restarts).
   - **Prompt-Injection Hooks** (`HookManager`): sanitizes plain, zero-width Unicode, and Base64 obfuscated injections, wraps tool data in `<untrusted_tool_data>`, and offloads oversized payloads with preview-first scanning (**0.61 ms** on 200 KB).
   - **Two-Tier Grounding Verifier** (`RuntimeVerifier`): fast deterministic checks (`SecretLeakGuard` with hard redaction fail-safe, O(M log N) `NumericGroundingGuard`, exact-token `PatternGroundingGuard`) + optional semantic `LLMJudgeVerifier`.
   - **Bounded Cooperative `ToolExecutor`**: caps threads under timeout storms via backpressure, cancels queued tasks on expiry, and halts the loop with `tool_outcome_unknown` if a write tool times out (preventing blind double-writes).
3. **KV-Cache Friendly & Cost-Controlled by Design**
   Single immutable `system` prefix + dynamic `<context_reminder>` in the latest user turn. Validated live against DeepSeek API at **84.71% average KV-cache hit rate** across multi-turn conversations with **1 reused HTTPS socket**. Separate per-turn `BudgetGuard` (steps + doom-loop) and cross-turn `QuotaTracker` (shared token/USD cap).
4. **Durable Workflows Without Duplicate Side Effects**
   `DurableWorkflow` + **`WorkflowContext.step_once(key, fn)`** commits side-effect idempotency keys atomically to SQLite—eliminating the classic HITL pause/resume double-execution trap at **6,425+ QPS**.
5. **Cloud-Free Observability & Bidirectional MCP**
   Zero-token offline trajectory replay under stricter policies (e.g., replay an L2 run under `L0_READ_ONLY`), OpenTelemetry GenAI 1.28.0 export with real per-tool durations, async Keep-Alive `push_otel_otlp(background=True)`, and zero-dependency `MCPServer` + thread-safe `MCPClient` (wrapping external MCP tools inside local L0–L3 sandboxes).

---

## Quickstart

### Install

```bash
git clone https://github.com/yujinhua1997-cmyk/nanoharness.git
cd nanoharness
pip install -e .
# Optional vectorized DuckDB retrieval & run analytics backend:
# pip install -e ".[duckdb]"
```

### 1. Minimal Guarded Agent (15 lines)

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
        print(res.reply)
        # L3 tools never execute silently — they return a signed, one-time PendingAction:
        if res.pending_actions:
            print(agent.execute_confirmed_action(res.pending_actions[0]))
```

### 2. Use Just One Component (Library, Not Lock-In)

Don't want a new agent loop? Import only the guardrails you need into your existing app:

```python
from nanoharness import DurableWorkflow, HumanReviewPause, PatternGroundingGuard, RuntimeVerifier, SecretLeakGuard

# Standalone evidence grounding verifier
verifier = RuntimeVerifier([SecretLeakGuard(), PatternGroundingGuard(name="id", pattern=r"\bREC-\d{4}\b")])
check = verifier.verify(reply_text="Verified REC-9999.", tool_outputs=['{"id": "REC-1042"}'])
assert not check.passed  # Catches fabricated REC-9999 deterministically at zero token cost

# Standalone durable workflow with at-most-once side effects across HITL resume
wf = DurableWorkflow()
def step(state, ctx):
    ticket = ctx.step_once("create_ticket", lambda: {"id": "T-1"})  # Runs once even across pause/resume
    if not state.get("approved"):
        raise HumanReviewPause({"ticket": ticket}, ttl_seconds=300)
    return {"done": True, "ticket": ticket}
wf.add_node("review", step)
```

### 3. Run the Included Examples

**With a Real LLM (OpenAI / DeepSeek / Local Ollama or vLLM):**

```bash
# OpenAI
OPENAI_API_KEY=sk-... PYTHONPATH=src python3 examples/quickstart_agent.py

# DeepSeek
DEEPSEEK_API_KEY=sk-... PYTHONPATH=src python3 examples/quickstart_agent.py

# Local Ollama / vLLM (no cloud key needed)
OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_MODEL=llama3.1 PYTHONPATH=src python3 examples/quickstart_agent.py
```

**Offline Guardrails Sandbox (`ScriptedMockLLM`):**

When no API key or `OPENAI_BASE_URL` is set, `quickstart_agent.py` falls back to the built-in `ScriptedMockLLM` so you can verify L0/L3 gates, prompt-injection sanitization, grounding self-correction, and OTel offline replay locally with zero token spend:

```bash
PYTHONPATH=src python3 examples/quickstart_agent.py
PYTHONPATH=src python3 examples/durable_workflow.py
```

---

## Measured Benchmarks

### A. Micro-Kernel & Local Concurrency (v0.6.0, Pure Stdlib Python, 0 Errors)

| Benchmark | Measured Result |
| :--- | :--- |
| Cold `import nanoharness` / RSS memory | **50.8 ms** / **29.7 MB** |
| Full `NanoAgent.run()` (`:memory:` / File WAL SQLite) | **5,170 QPS** (P50 `0.18 ms`) / **3,780 QPS** (P50 `0.24 ms`) |
| Single-file WAL concurrency (4 / 8 / 16 threads) | **3,134** / **3,205** / **2,937 QPS** (0 `SQLITE_BUSY` errors) |
| `DurableWorkflow` + `step_once` (File WAL) | **6,425+ QPS** (P50 `0.10 ms`, P95 `0.13 ms`) |
| 3-layer memory search (5,000 / 20,000 rows) | P50 **`0.62 ms`** / **`0.83 ms`** |
| `HookManager` large payload sanitization (200 KB) | P50 **`0.61 ms`** |
| `PatternGroundingGuard` early exit (200 KB corpus, no match) | **`0.0004 ms`** (400 ns) |
| `OpenAICompatibleClient` Keep-Alive (50 local calls) | **1 TCP connection** (98% reuse) |

### B. Real Live LLM Benchmark (DeepSeek API, v0.6.0)

| Live Scenario | Measured Result |
| :--- | :--- |
| 5-turn persistent session KV-cache hit rate (Turns 2–5) | **84.71% avg** (peak **87.14%**), **1** reused HTTPS socket |
| 4-thread concurrent live runs (8 ReAct tool-calling runs) | **3.23× speedup** (`2.53 s` wall vs `8.18 s` sum), **0 errors**, **4** pooled sockets |
| Parallel 3-tool call + nested `dataclass` `response_model` | **1.49 s** end-to-end, hydrated cleanly on 1st pass |
| `deepseek-reasoner` multi-turn tool loop (`reasoning_content` echo) | **0.86 s**, 0 protocol errors, grounded |
| Framework overhead vs real LLM latency | **`0.24 ms` / `~900 ms` (< 0.05%)** |

---

## Framework Comparison

| Dimension | NanoHarness | LangChain / LangGraph | PydanticAI | OpenAI Agents SDK | CrewAI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero core dependencies** | ✅ `dependencies = []` | ❌ Heavy tree | ❌ Pydantic + deps | ❌ OpenAI SDK | ❌ Heavy tree |
| **Provider-neutral (OpenAI / DeepSeek / Ollama)** | ✅ Native | ✅ | ✅ | ⚠️ OpenAI-first | ✅ |
| **Built-in L0–L3 permissions & HMAC L3 approval** | ✅ Built-in | ⚠️ DIY | ⚠️ DIY | ⚠️ Basic | ❌ |
| **Built-in prompt-injection hooks & isolation** | ✅ Plain + Unicode + Base64 | ⚠️ DIY | ⚠️ DIY | ⚠️ Guardrail hooks | ❌ |
| **Built-in grounding verifier & secret fail-safe** | ✅ 2-tier pluggable | ⚠️ DIY | ⚠️ Schema only | ⚠️ DIY | ❌ |
| **Node-level side-effect idempotency (`step_once`)** | ✅ Built-in | ⚠️ Node re-run risk | ❌ | ❌ | ❌ |
| **Local zero-token offline replay + OTel 1.28** | ✅ Cloud-free | ⚠️ LangSmith-centric | ⚠️ Logfire-centric | ⚠️ OpenAI traces | ❌ |
| **Native `async/await` & token streaming** | ⚠️ Sync core (roadmap) | ✅ | ✅ | ✅ | ⚠️ Partial |
| **Large ecosystem of prebuilt SaaS connectors** | ❌ Minimalist core | ✅ Huge | ⚠️ Growing | ⚠️ Moderate | ✅ Moderate |

---

## Architecture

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

### Core Modules

| Module | Responsibility |
| :--- | :--- |
| `nanoharness.llm` | `OpenAICompatibleClient` (HTTP/1.1 Keep-Alive pool, `NO_PROXY`, multi-origin LRU, SSE `chat_stream`, KV-cache parsing, `o1`/`o3` & `deepseek-reasoner`) + `ScriptedMockLLM` |
| `nanoharness.tools` | Declarative `@tool(tier=...)`, nested `dataclass`/`TypedDict` JSON Schema inference, strict argument validation & coercion |
| `nanoharness.agent` | `NanoAgent`, `run_stream()`, `response_model` recursive hydration, signed one-time L3 approval |
| `nanoharness.execution` | `ToolExecutor` & `ToolContext` (bounded reusable pool, cooperative cancel, backpressure, write-timeout protection) |
| `nanoharness.harness` | `PermissionGateway`, `BudgetGuard`, `QuotaTracker`, `HookManager`, `RuntimeVerifier`, `FlightRecorder` |
| `nanoharness.memory` | `SQLiteMemoryStore` (shared per-file WAL lock, 3-layer memory, two-stage FTS5/CJK + binary `BLOB` `embedding_fn` RRF, conflict resolution, persistent L3 proposals) |
| `nanoharness.retrieval` | `RetrievalBackend` Protocol & optional `DuckDBRetrieval` vectorized index ([docs/retrieval.md](./docs/retrieval.md)) |
| `nanoharness.persistence` | `RunBackend` Protocol, `SQLiteRunBackend`, & optional `DuckDBRunBackend` ([docs/persistence.md](./docs/persistence.md)) |
| `nanoharness.workspace` | `UserWorkspace` isolated per-principal agent, registry, stores, and artifacts |
| `nanoharness.router` | `ModelRouter` (adaptive fast vs. reasoner routing, lookup guard, error fallback) |
| `nanoharness.skills` | `SkillRegistry` (`SKILL.md` progressive disclosure catalog + on-demand SOP loading) |
| `nanoharness.subagent` | `SubagentRunner` (isolated L0 read-only ReAct subagent, recursion-blocked, nested OTel spans) |
| `nanoharness.workflow` | `DurableWorkflow` (SQLite checkpoints, `WorkflowContext.step_once()` idempotency, HITL TTL, bounded fan-out) |
| `nanoharness.mcp` | Bidirectional zero-dependency stdio `MCPServer` & thread-safe timeout-protected `MCPClient` |
| `nanoharness.evals` | `TrajectoryEval` CI assertion runner |

---

## Honest Limitations & Non-Goals

We believe great open-source libraries are transparent about where they shine—and where they don't.

### Current Limitations (On the Roadmap)
1. **Synchronous Core (No Native `async`/`await` Yet)**: `NanoAgent` and `OpenAICompatibleClient` use a synchronous threaded model. It handles dozens of concurrent requests cleanly (`3,000+ QPS` local, `3.23×` speedup on 4 threads live), but high-fanout ASGI gateways (hundreds of simultaneous open LLM connections in FastAPI/Starlette) currently require `asyncio.to_thread` until an async wrapper lands.
2. **Step-Level Streaming vs. Token-Level Streaming**: `run_stream()` streams real-time step events (`route`, `tool_start`, `pending_action`, `tool_result`, `verifier_retry`, `final`), while the final assistant text is buffered until `RuntimeVerifier` completes (so hallucinated or leaked tokens aren't emitted prematurely). True token-by-token streaming with post-stream verification badges is planned as an opt-in mode.
3. **Single-Node SQLite Default for Sessions & Workflow Checkpoints**: While `RunBackend` and `RetrievalBackend` are already pluggable Protocols (with optional DuckDB adapters), session/memory tables and `DurableWorkflow` checkpoints currently ship with SQLite only. Multi-pod Kubernetes deployments needing shared cluster state will need `SessionBackend` / `CheckpointBackend` (PostgreSQL / Redis) adapters.
4. **OpenAI-Compatible Protocol Focus**: Native Anthropic Messages explicit `cache_control` breakpoints and remote Streamable HTTP MCP transport (beyond stdio) are not yet built in.

### Intentional Non-Goals (Keeping the Micro-Kernel Clean)
- **No Built-In OS / Container Code-Execution Sandbox**: NanoHarness enforces application-layer L0–L3 tool permissions, not OS-level isolation. If you expose arbitrary shell or Python execution tools, run them inside Docker, gVisor, Firecracker, or E2B.
- **No 200+ Prebuilt SaaS/PDF Connectors**: Use standard Python libraries or connect external MCP servers safely via `MCPClient`.
- **No Visual Drag-and-Drop Canvas**: NanoHarness is code-first for version control, deterministic CI testing, and zero black-box abstractions.

---

## Roadmap

- [ ] **v0.7**: `AsyncNanoAgent` & `AsyncOpenAICompatibleClient` for native ASGI / FastAPI concurrency; opt-in `run_stream(stream_tokens=True)` with post-stream audit event.
- [ ] **v0.8**: `SessionBackend` & `CheckpointBackend` Protocols (reference PostgreSQL / Redis adapters for multi-pod deployments).
- [ ] **v0.9**: Native Anthropic Messages adapter (`cache_control: ephemeral`) & remote Streamable HTTP `MCPClient`.

---

## Development, Security & Contributing

```bash
# Run full test suite with strict ResourceWarning enforcement (81 tests)
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -v
```

- Changelog: [CHANGELOG.md](./CHANGELOG.md)
- Contributing guide: [CONTRIBUTING.md](./CONTRIBUTING.md)
- Security policy: [SECURITY.md](./SECURITY.md)
- License: [MIT](./LICENSE)
