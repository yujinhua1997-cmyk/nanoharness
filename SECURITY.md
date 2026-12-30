# Security policy

NanoHarness is an alpha library. Security fixes target the current development branch. There is no maintenance commitment for older snapshots.

## Reporting an issue

Use **Security → Report a vulnerability** on the GitHub repository if private reporting is enabled. If that option is unavailable, open a public issue requesting a private contact channel without including sensitive details. Wait for a private channel before sharing a reproduction. Include the affected version, Python and SQLite versions, expected behavior, observed impact and a minimal example using synthetic data. Never include real credentials, approval payloads, user messages or database files.

## Deployment boundaries

- Run trusted Python tools only. Tool tiers are application declarations. They do not isolate code or restrict OS permissions. Limit filesystem, network and credential access externally. An execution timeout cannot terminate a running thread.
- Keep approval secrets and signed proposals private. Authenticate the human approver in your application. Rotate approval secrets when changing the meaning of registered tools. Persisted approvals require the same trusted store and secret across restarts.
- Separate trust domains with independent databases, registries and artifact directories. Session IDs do not isolate long-term memory. Restrict access to the database, token index, WAL files, traces, backups, logs and exported telemetry.
- Output validation and prompt filtering have limited pattern coverage. Review data before exporting it. Existing tapes and raw application inputs can contain sensitive information.
- Reconcile unresolved workflow claims with the external service before resuming. Keep external writes idempotent. A local SQLite transaction cannot guarantee delivery to another system.

## Optional retrieval and workspaces

Bind workspaces to a trusted application identity. The directory name is hashed for safe path construction and does not encrypt data. Keep the workspace root under application control. Avoid sharing stateful model clients or tools between identities. Tokens and vectors sent to a retrieval backend may disclose user data. Enforce namespace isolation at the backend and include index copies in deletion and backup policies. Never use a cloned source database with the same index as an independent tenant.

Oversized artifacts contain untrusted tool text after basic secret masking. Custom post hooks and injection detection apply only to the preview. Restrict artifact access and retention, or disable offloading.
