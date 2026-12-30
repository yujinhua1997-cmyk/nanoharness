# Changelog

## 0.6.0

- Coordinate SQLite writers by process and canonical file path. Reset the weak lock registry after fork.
- Avoid decoding discarded recorder results and serialize JSONL batch appends per recorder.
- Reuse the HTTP pool implementation for OTLP and add opt-in bounded background delivery.

- Add atomic message and run batches. Automatically generated SQLite sessions commit with the first user message.
- Support interchangeable SQLite and optional DuckDB run storage with redaction before persistence. Workspace factories receive the tenant directory.
- Expose the workflow checkpoint protocol while keeping step claims independent of batch imports.

## 0.5.1

- SQLite stores and UserWorkspace default to NORMAL. Set `synchronous="FULL"` to retain the previous file durability setting. A fresh workflow skips its empty initial checkpoint and saves its final node with completion.
- Timed-out queued tools release capacity immediately. Unexpected worker exceptions produce individual tool failures. Worker-local subagent records are cleared on failure.
- Pool direct HTTP connections per origin, honor NO_PROXY and omit temperature for reasoning models in both chat modes.
- Skip evidence scans when replies contain no identifiers requiring verification.

## 0.5.0

- File stores use persistent thread-local WAL handles. Concurrent readers bypass the writer lock. Short-lived workers release their handles on exit.
- Agent-owned tool pools start on demand, default to four workers and reject submissions during timeout saturation. Single tools without timeouts run inline.
- Bounded recall defaults to 250 candidates plus up to 100 FTS5 matches. Local dense scans are exhaustive up to 2,000 active rows by default. New embeddings use float32 BLOBs. Back up files before migration. Older clients cannot read the new vector representation.
- Large outputs are redacted before storage. Only previews pass through injection filters and custom post hooks. Numeric checks use sorted unique evidence and binary search.
- Chat and streaming share a bounded keep-alive pool with proxy fallback. Close the client and partially consumed streams explicitly.

## 0.5.0a1 · Preview

First public alpha candidate. Python 3.11+ and SQLite are sufficient for the default runtime.

### Added

- Pluggable candidate retrieval via `RetrievalBackend` with an optional DuckDB adapter, revision tracking, incremental synchronization and SQLite fallback.
- Per-user `UserWorkspace` for memory, approvals, traces, workflow checkpoints, artifacts and tool registration.
- Bounded `ToolExecutor`, batch deadlines, overload reporting and cooperative cancellation via `current_tool_context()`.
- Offline benchmarks, wheel CI, security policy and contributor guide.

### Changed

- File-backed stores reuse connections. Close agents before their stores. Reopen stores in child processes.
- Memory stores automatically build a token index. Back up databases before upgrading. Stop older workers before migration.
- Long histories preserve recent messages and compact earlier pages. Structured results are constructed only after verification.
- Duplicate tool names raise `ValueError`. Late registrations cannot lower declared risk. New recordings exclude approval signatures.
- Workflow steps persist claims before invoking callbacks. An unresolved claim raises `StepUnresolvedError` on retry. Reconcile the external outcome before resuming.
- A running write that times out stops the agent with `tool_outcome_unknown`. A timed-out confirmed action can return `executed=None`. An approval is consumed even when submission fails. Do not automatically retry uncertain actions.

### Limitations

Candidate limits trade recall for latency. Authentication, execution isolation, service-level timeouts and external idempotency remain application responsibilities. Existing databases are not automatically split by user.
