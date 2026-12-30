# NanoHarness（中文文档）

**极简、灵活、零依赖、开箱即用的 Python Agent 运行时与工程护栏（Harness）微内核。**

[English README](./README.md)

NanoHarness 只专注做好 **Agent 运行时本身**，不掺杂特定业务代码、不做黑盒链式封装、不绑定任何大模型厂商。核心包 **`dependencies = []`**（纯 Python 3.11+ 标准库 + 线程级 WAL SQLite，可选 `nanoharness[duckdb]` 扩展），既能 15 行开箱即用，也能把任意子模块单独 `import` 组装进你自己的系统。

---

## 核心特性（v0.6.0）

1. **极简零依赖 + 内置 Keep-Alive 长连接池**：核心 `dependencies = []`，开箱直连 OpenAI / DeepSeek / Qwen / vLLM / Ollama 等任意 OpenAI 兼容接口（原生兼容 `deepseek-reasoner` 多轮 `reasoning_content`、`o1`/`o3` 参数规范、`NO_PROXY` 与多 Origin 连接复用）。
2. **高度灵活、多租户开箱隔离**：每个组件均可独立复用；提供 `UserWorkspace` 一键按用户身份隔离目录、数据库、Artifact 与工具注册表；提供可插拔 `RetrievalBackend`（含可选 `DuckDBRetrieval`）与 `RunBackend`（`SQLiteRunBackend` / `DuckDBRunBackend`）。
3. **生产级安全与可靠性护栏**：
   - **L0–L3 权限门禁 + 防篡改审批**：L3 高危工具自动生成带 **HMAC-SHA256 签名 + TTL 过期 + SQLite 原子防重放** 的 `PendingAction`，跨服务重启依然安全有效。
   - **有界协作式 `ToolExecutor`**：复用固定上限线程池、支持 `ToolContext` 协作取消、超时自动取消排队任务、超时风暴背压拒载，且写工具超时立即进入 `tool_outcome_unknown` 防止盲目重试双写。
   - **防提示词注入 Hooks**：自动识别明文、零宽字符混淆、Base64 编码隐藏注入，包裹 `<untrusted_tool_data>` 隔离标签；超大输出采用**先落盘脱敏再清洗预览**策略，200 KB 仅需 `0.6 ms`。
   - **插件化零幻觉 Verifier**：内置密钥防泄露 `SecretLeakGuard`（重试耗尽强制脱敏兜底）、O(M log N) 二分数值校验 `NumericGroundingGuard`、精确词元早退插件 `PatternGroundingGuard` 与二阶语义裁判 `LLMJudgeVerifier`。
   - **KV-Cache 友好 + 强类型入出参**：单一静态 `system` 前缀 + `<context_reminder>`；嵌套 `dataclass`/`TypedDict` 工具校验纠偏 + `run(..., response_model=MyDataclass)` 递归实例化。
   - **节点内幂等持久工作流**：`DurableWorkflow` + `ctx.step_once(key, fn)` 保证崩溃恢复与 HITL 暂停恢复时外部副作用**至多执行一次**。
   - **双向 MCP & OTel 1.28.0 可观测**：零依赖 `MCPServer` + 线程安全带超时的 `MCPClient`，本地零 Token 离线策略回放，精确工具级真实耗时 Span，支持 `push_otel_otlp(..., background=True)` 异步长连接上报。

---

## v0.6.0 实测性能（纯 Python 标准库，0 外部依赖）

| 压测维度 | 实测表现 |
| :--- | :--- |
| 冷启动 / 常驻内存 RSS | **50.8 ms** / **29.7 MB** |
| 完整 `NanoAgent.run()`（内存库 / 文件 WAL） | **5,170 QPS**（P50 `0.18 ms`）/ **3,780 QPS**（P50 `0.24 ms`） |
| 单文件 WAL 并发（4 / 8 / 16 线程，0 错误） | **3,134** / **3,205** / **2,937 QPS** |
| `DurableWorkflow` + `step_once`（文件 WAL） | **6,425+ QPS**（P50 `0.10 ms`） |
| 三层记忆两阶段检索（5,000 / 20,000 条） | P50 **`0.62 ms`** / **`0.83 ms`** |
| 大载荷 Hooks 清洗（200 KB） | P50 **`0.61 ms`** |
| HTTP/1.1 Keep-Alive（连续 50 次请求） | **仅 1 次 TCP 握手**（98% 复用） |

---

## 快速运行示例

### 1. 接入真实大模型（OpenAI / DeepSeek / 本地 Ollama·vLLM）

通过环境变量配置 API Key 或本地兼容端点，`quickstart_agent.py` 会自动调用真实大模型：

```bash
# DeepSeek
DEEPSEEK_API_KEY=sk-... PYTHONPATH=src python3 examples/quickstart_agent.py

# OpenAI
OPENAI_API_KEY=sk-... PYTHONPATH=src python3 examples/quickstart_agent.py

# 本地部署的 Ollama / vLLM（无需云端 Key）
OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_MODEL=llama3.1 PYTHONPATH=src python3 examples/quickstart_agent.py
```

### 2. 离线护栏机制演练（内置 `ScriptedMockLLM` 模拟桩）

未设置 API Key 与 `OPENAI_BASE_URL` 时，`quickstart_agent.py` 会自动使用内置的确定性 `ScriptedMockLLM` 模拟模型交互，方便零 Token 成本直观体验 L0/L3 权限门禁、防注入清洗、零幻觉自纠、OTel 导出与离线审计回放；`durable_workflow.py` 为纯确定性工作流示例（Checkpoint + `step_once` 幂等 + HITL）：

```bash
PYTHONPATH=src python3 examples/quickstart_agent.py
PYTHONPATH=src python3 examples/durable_workflow.py
```

---

## 运行全部单元测试

```bash
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -v
```
