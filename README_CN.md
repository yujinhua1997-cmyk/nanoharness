<div align="center">

# NanoHarness

**极简、零依赖、安全优先的 Python Agent 运行时与工程护栏（Harness）微内核。**

[![CI](https://github.com/yujinhua1997-cmyk/nanoharness/actions/workflows/ci.yml/badge.svg)](https://github.com/yujinhua1997-cmyk/nanoharness/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](./pyproject.toml)
[![Version](https://img.shields.io/badge/version-0.6.0-informational.svg)](./CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

[核心优势](#为什么选择-nanoharness) · [快速上手](#快速上手) · [实测性能](#实测性能基准) · [框架对比](#与主流开源框架对比) · [架构设计](#架构与模块一览) · [坦诚的局限与取舍](#当前局限与刻意不做non-goals) · [English README](./README.md)

</div>

---

大多数 Agent 框架为 **5 分钟跑出 Demo** 而设计，但一上生产就会在失控死循环、提示词注入、静默幻觉、KV-Cache 前缀失效、HITL 恢复重复触发副作用、以及臃肿的依赖树上频繁踩坑。

**NanoHarness** 走相反的路线：一个纯粹、**零核心依赖（`dependencies = []`）** 的 Python 微内核，把生产环境真正绕不开的**安全护栏、零幻觉核验、成本熔断、幂等工作流与离线回放**做成开箱即用且可单独拆解的标准原语。

---

## 为什么选择 NanoHarness？

1. **零核心依赖、极致轻量（`dependencies = []`）**
   纯 Python 3.11+ 标准库 + WAL SQLite。冷启动 **50.8 ms**，常驻内存 **29.7 MB**，完整框架自身开销仅 **0.24 ms**。内置纯标准库 HTTP/1.1 Keep-Alive 连接池，直接对接 OpenAI / DeepSeek / Qwen / vLLM / Ollama 等任意兼容接口。
2. **安全与可靠性护栏原生一体化**
   - **L0–L3 默认关闭权限门禁（`PermissionGateway`）**：L3 高危工具绝不静默执行，自动生成带 **HMAC-SHA256 签名 + TTL 过期 + SQLite 原子防重放** 的 `PendingAction`，服务重启后依然防篡改、防双花。
   - **防提示词注入 Hooks（`HookManager`）**：自动识别明文、零宽 Unicode 混淆、Base64 编码隐藏注入，包裹 `<untrusted_tool_data>` 隔离标签；超大工具输出采用**先脱敏落盘再清洗预览**策略，200 KB 仅需 **0.61 ms**。
   - **双层零幻觉核验（`RuntimeVerifier`）**：一阶极速确定性规则（`SecretLeakGuard` 含密钥硬脱敏兜底、O(M log N) 二分 `NumericGroundingGuard`、精确词元早退 `PatternGroundingGuard`）+ 二阶可选语义裁判 `LLMJudgeVerifier`。
   - **有界协作式 `ToolExecutor`**：超时风暴自动背压拒载防僵尸线程爆炸、超时即时取消排队任务；写工具超时立刻中止循环返回 `tool_outcome_unknown`，杜绝盲目重试造成重复写入。
3. **原生 KV-Cache 友好 + 预算与配额分离**
   单一不可变 `system` 静态前缀 + 最新 `user` 消息尾部 `<context_reminder>` 动态注入。实测对接 DeepSeek API 连续对话 **KV-Cache 平均命中率达 84.71%**，5 轮复用 **1 条** HTTPS 长连接。单轮 `BudgetGuard`（步数 + 死循环）与跨轮 `QuotaTracker`（共享 Token/费用上限）解耦。
4. **节点内副作用幂等持久工作流**
   `DurableWorkflow` + **`WorkflowContext.step_once(key, fn)`** 将外部副作用幂等键原子落库，彻底根治 HITL 暂停恢复或崩溃重跑时重复执行外部动作的经典陷阱，文件 WAL 实测 **6,425+ QPS**。
5. **不绑商业云的可观测 + 双向 MCP**
   本地 SQLite/JSONL 黑匣子支持**零 Token 离线切换更严权限策略回放审计**；标准 OpenTelemetry GenAI 1.28.0 导出（含真实工具级耗时）+ 异步长连接 `push_otel_otlp(background=True)`；双向零依赖 `MCPServer` & 线程安全 `MCPClient`（把外部不受信任的 MCP 工具自动套进本地 L0–L3 安全沙箱）。

---

## 快速上手

### 安装

```bash
git clone https://github.com/yujinhua1997-cmyk/nanoharness.git
cd nanoharness
pip install -e .
# 可选：启用 DuckDB 向量检索与运行分析后端
# pip install -e ".[duckdb]"
```

### 1. 15 行搭建带护栏的 Agent

```python
from nanoharness import NanoAgent, OpenAICompatibleClient, ToolRegistry, ToolRiskTier

tools = ToolRegistry()

@tools.tool(tier=ToolRiskTier.L0_READ_ONLY)
def get_item(item_id: str) -> dict:
    return {"item_id": item_id, "price": 49.5, "status": "ready"}

@tools.tool(tier=ToolRiskTier.L3_CONFIRM_REQUIRED)
def delete_item(item_id: str) -> dict:
    return {"deleted": item_id}

with OpenAICompatibleClient(api_key="sk-...", base_url="https://api.deepseek.com/v1") as llm:
    with NanoAgent(llm=llm, tools=tools) as agent:
        res = agent.run("查询 item-42 并准备删除操作。")
        print(res.reply)
        # L3 高危工具不会静默执行，而是返回签名的一次性 PendingAction 供人工确认：
        if res.pending_actions:
            print(agent.execute_confirmed_action(res.pending_actions[0]))
```

### 2. 可拆可合：只单独引入你需要的一个护栏

不想换掉现有主循环？任意组件都可以像普通工具库一样单独 `import`：

```python
from nanoharness import DurableWorkflow, HumanReviewPause, PatternGroundingGuard, RuntimeVerifier, SecretLeakGuard

# 单独使用零幻觉校验器（精确词元匹配，杜绝子串穿透）
verifier = RuntimeVerifier([SecretLeakGuard(), PatternGroundingGuard(name="id", pattern=r"\bREC-\d{4}\b")])
check = verifier.verify(reply_text="已核实 REC-9999。", tool_outputs=['{"id": "REC-1042"}'])
assert not check.passed  # 零 Token 成本拦截编造的 REC-9999

# 单独使用带 step_once 幂等原语的持久工作流
wf = DurableWorkflow()
def step(state, ctx):
    ticket = ctx.step_once("create_ticket", lambda: {"id": "T-1"})  # 崩溃/HITL 恢复绝不重复执行
    if not state.get("approved"):
        raise HumanReviewPause({"ticket": ticket}, ttl_seconds=300)
    return {"done": True, "ticket": ticket}
wf.add_node("review", step)
```

### 3. 运行内置示例

**接入真实大模型（OpenAI / DeepSeek / 本地 Ollama·vLLM）：**

```bash
# DeepSeek
DEEPSEEK_API_KEY=sk-... PYTHONPATH=src python3 examples/quickstart_agent.py

# OpenAI
OPENAI_API_KEY=sk-... PYTHONPATH=src python3 examples/quickstart_agent.py

# 本地部署的 Ollama / vLLM（无需云端 Key）
OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_MODEL=llama3.1 PYTHONPATH=src python3 examples/quickstart_agent.py
```

**离线护栏机制演练（内置 `ScriptedMockLLM` 模拟桩）：**

未设置 API Key 与 `OPENAI_BASE_URL` 时，`quickstart_agent.py` 自动回退至内置 `ScriptedMockLLM`，用于零 Token 成本本地验证权限门禁、防注入清洗、零幻觉自纠与 OTel 离线回放：

```bash
PYTHONPATH=src python3 examples/quickstart_agent.py
PYTHONPATH=src python3 examples/durable_workflow.py
```

---

## 实测性能基准

### A. 微内核与本地高并发压测（v0.6.0，纯标准库，0 错误）

| 压测维度 | 实测表现 |
| :--- | :--- |
| 冷启动 `import nanoharness` / 常驻内存 RSS | **50.8 ms** / **29.7 MB** |
| 完整 `NanoAgent.run()`（`:memory:` / 文件 WAL） | **5,170 QPS**（P50 `0.18 ms`）/ **3,780 QPS**（P50 `0.24 ms`） |
| 单文件 WAL 并发（4 / 8 / 16 线程） | **3,134** / **3,205** / **2,937 QPS**（0 锁冲突错误） |
| `DurableWorkflow` + `step_once`（文件 WAL） | **6,425+ QPS**（P50 `0.10 ms`，P95 `0.13 ms`） |
| 三层记忆两阶段检索（5,000 / 20,000 条） | P50 **`0.62 ms`** / **`0.83 ms`** |
| 大载荷 Hooks 清洗（200 KB） | P50 **`0.61 ms`** |
| `PatternGroundingGuard` 无命中早退（200 KB 语料） | **`0.0004 ms`**（400 纳秒） |
| HTTP/1.1 Keep-Alive（本地连续 50 次请求） | **仅 1 次 TCP 握手**（98% 复用） |

### B. 真实大模型实网压测（DeepSeek API，v0.6.0）

| 实网场景 | 实测结果 |
| :--- | :--- |
| 5 轮连续会话 KV-Cache 命中率（Turn 2–5） | **平均 84.71%**（峰值 **87.14%**），全程仅用 **1 条** HTTPS 长连接 |
| 4 线程并发实网压测（8 次完整 ReAct 工具运行） | **3.23× 真实并行加速**（墙钟 `2.53 s` vs 累加 `8.18 s`），**0 错误**，连接池精准复用 **4 条** socket |
| 单轮 3 并发工具调用 + 嵌套 `dataclass` `response_model` | **1.49 s** 端到端完成，一次通过校验并递归实例化 |
| `deepseek-reasoner` 多轮工具调用（`reasoning_content` 回传） | **0.86 s** 完成，0 协议报错，通过接地校验 |
| 框架税占实网端到端耗时比例 | **`0.24 ms` / `~900 ms`（< 0.05%）** |

---

## 与主流开源框架对比

| 维度 | NanoHarness | LangChain / LangGraph | PydanticAI | OpenAI Agents SDK | CrewAI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **零核心依赖** | ✅ `dependencies = []` | ❌ 重依赖树 | ❌ Pydantic 等 | ❌ OpenAI SDK | ❌ 重依赖树 |
| **模型中立（OpenAI / DeepSeek / Ollama）** | ✅ 原生 | ✅ | ✅ | ⚠️ 偏重 OpenAI | ✅ |
| **内置 L0–L3 权限与 HMAC 一次性审批** | ✅ 原生内置 | ⚠️ 需自建 | ⚠️ 需自建 | ⚠️ 基础级 | ❌ |
| **内置防提示词注入 Hooks 与数据隔离** | ✅ 明文+零宽+Base64 | ⚠️ 需自建 | ⚠️ 需自建 | ⚠️ 需自写 | ❌ |
| **内置双层零幻觉 Verifier + 密钥硬脱敏** | ✅ 插件化内置 | ⚠️ 需自建 | ⚠️ 仅 Schema | ⚠️ 需自建 | ❌ |
| **节点内副作用幂等原语（`step_once`）** | ✅ 原生内置 | ⚠️ 恢复重跑节点风险 | ❌ | ❌ | ❌ |
| **本地零 Token 离线策略回放 + OTel 1.28** | ✅ 不绑商业云 | ⚠️ 强引导 LangSmith | ⚠️ 偏 Logfire | ⚠️ OpenAI Traces | ❌ |
| **原生 `async/await` 与逐字流式** | ⚠️ 同步核（路线图） | ✅ | ✅ | ✅ | ⚠️ 部分支持 |
| **海量现成 SaaS/PDF 连接器生态** | ❌ 坚持微内核 | ✅ 极丰富 | ⚠️ 成长中 | ⚠️ 中等 | ✅ 中等 |

---

## 架构与模块一览

```mermaid
flowchart LR
    U[用户 / 应用] --> R[ModelRouter<br/>快/推理路由 + 报错降级]
    R --> A[NanoAgent ReAct 主循环<br/>单一静态 System + ToolExecutor]
    A <--> M[SQLiteMemoryStore<br/>三层记忆 + FTS5/CJK/向量 RRF + RetrievalBackend]
    A --> P[PermissionGateway<br/>L0-L3 默认关闭权限沙箱]
    P -->|L3 人工确认| HITL[签名 PendingAction<br/>HMAC + TTL + 防重放]
    P -->|允许执行| H1[PreToolUse Hooks<br/>防记忆投毒]
    H1 --> T[ToolRegistry / Skills / L0 Subagent / MCPClient]
    T --> H2[PostToolUse Hooks<br/>先落盘再清洗 + 有界 Artifact]
    H2 --> B[BudgetGuard & QuotaTracker<br/>KV-Cache 计费 + 死循环熔断]
    B --> V[RuntimeVerifier<br/>密钥 + 二分数值 + 精确词元 + 语义裁判]
    V --> F[FlightRecorder + RunBackend<br/>离线回放 + OTel 1.28.0 / 异步 OTLP]
```

| 模块 | 职责说明 |
| :--- | :--- |
| `nanoharness.llm` | `OpenAICompatibleClient`（HTTP/1.1 Keep-Alive、遵守 `NO_PROXY`、多 Origin LRU、SSE `chat_stream`、`o1`/`o3` 与 `deepseek-reasoner` 兼容）+ `ScriptedMockLLM` |
| `nanoharness.tools` | 声明式 `@tool(tier=...)`、嵌套 `dataclass`/`TypedDict` JSON Schema 推导、运行时严格校验与安全类型纠偏 |
| `nanoharness.agent` | `NanoAgent`、`run_stream()`、`response_model` 递归实例化、防篡改一次性 L3 审批 |
| `nanoharness.execution` | `ToolExecutor` & `ToolContext`（有界复用线程池、协作式取消、超时背压、写工具超时停机保护） |
| `nanoharness.harness` | `PermissionGateway`、`BudgetGuard`、`QuotaTracker`、`HookManager`、`RuntimeVerifier`、`FlightRecorder` |
| `nanoharness.memory` | `SQLiteMemoryStore`（同文件共享 WAL 写锁、三层记忆、两阶段 FTS5/CJK + 二进制 `BLOB` `embedding_fn` RRF、冲突消解、持久化审批表） |
| `nanoharness.retrieval` | `RetrievalBackend` 协议与可选 `DuckDBRetrieval` 向量化索引（见 [docs/retrieval.md](./docs/retrieval.md)） |
| `nanoharness.persistence` | `RunBackend` 协议、`SQLiteRunBackend` 与可选 `DuckDBRunBackend`（见 [docs/persistence.md](./docs/persistence.md)） |
| `nanoharness.workspace` | `UserWorkspace` 按用户身份隔离目录、数据库、Artifact 与工具注册表 |
| `nanoharness.router` / `skills` / `subagent` | 自适应模型路由、`SKILL.md` 渐进披露、L0 只读防递归 Subagent（嵌套 OTel 父子 Span） |
| `nanoharness.workflow` | `DurableWorkflow`（SQLite Checkpoint、`ctx.step_once()` 幂等、HITL TTL、有界波次并发） |
| `nanoharness.mcp` / `evals` | 双向零依赖 stdio `MCPServer` & 线程安全 `MCPClient`、`TrajectoryEval` CI 评测断言 |

---

## 当前局限与刻意不做（Non-Goals）

我们相信真正靠谱的开源项目应该把**短板和边界**同样摊在明面上，帮助你做理性的技术选型。

### 当前存在的不足（后续版本路线图）
1. **同步线程内核（尚未提供原生 `async`/`await`）**：`NanoAgent` 与 `OpenAICompatibleClient` 目前基于同步多线程模型，中小并发表现优异（单机 `3,000+ QPS`、实网 4 线程 `3.23×` 加速）；但在 FastAPI / Starlette 单进程挂起数百个慢 LLM 长连接的高扇出场景下，目前需配合 `asyncio.to_thread` 使用，原生异步核待后续补齐。
2. **步骤级流式，暂未开放逐字 Token 级流式**：`run_stream()` 目前实时推送步骤事件（`route` / `tool_start` / `pending_action` / `tool_result` / `verifier_retry` / `final`），最终文本会等 `RuntimeVerifier` 通过后再完整输出（避免把未核验的幻觉或敏感字先吐给前端）。边吐字边后置审计的模式仍在规划中。
3. **会话与工作流 Checkpoint 默认仍为单机 SQLite**：`RunBackend` 与 `RetrievalBackend` 已完成插件化抽象（含可选 DuckDB 后端），但会话/记忆主表与 `DurableWorkflow` Checkpoint 目前仅提供 SQLite 实现；若要在多副本 K8s 集群跨节点共享状态，还需补齐 PostgreSQL / Redis 适配器。
4. **聚焦 OpenAI 兼容协议**：Anthropic Messages 原生显式 `cache_control` 断点与远程云端 Streamable HTTP MCP 传输（目前支持 stdio）尚未内置。

### 刻意不做（保持微内核克制）
- **不内置 OS / 容器级代码执行沙箱**：NanoHarness 负责应用层 L0–L3 工具权限隔离，不替代 Docker / gVisor / Firecracker / E2B；若要暴露任意 Shell 或代码执行工具，请结合容器沙箱使用。
- **不堆砌上百个第三方 SaaS / PDF 连接器**：保持核心零依赖，推荐直接用标准 Python 库或通过 `MCPClient` 安全接入外部 MCP Server。
- **不做可视化拖拽画布**：坚持 Code-First，确保完整的 Git 评审、单元测试与零黑盒可调试性。

---

## 演进路线图

- [ ] **v0.7**：原生异步 `AsyncNanoAgent` 与 `AsyncOpenAICompatibleClient`；支持可选 `run_stream(stream_tokens=True)` 逐字流式 + 尾部审计事件。
- [ ] **v0.8**：抽离 `SessionBackend` 与 `CheckpointBackend` 协议，提供 PostgreSQL / Redis 参考适配器以支持多副本集群部署。
- [ ] **v0.9**：Anthropic 原生协议适配器（`cache_control: ephemeral`）与远程 Streamable HTTP `MCPClient`。

---

## 开发、安全与贡献

```bash
# 运行严格零告警全量测试（81 项单测）
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -v
```

- 更新日志：[CHANGELOG.md](./CHANGELOG.md)
- 贡献指南：[CONTRIBUTING.md](./CONTRIBUTING.md)
- 安全策略：[SECURITY.md](./SECURITY.md)
- 开源协议：[MIT](./LICENSE)
