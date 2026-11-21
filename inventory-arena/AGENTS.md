# AGENTS.md

Guidance for coding agents working in `inventory-arena/`.

The package provides Arena, the service runtime used by external manager
agents. Arena owns experiment and subagent services, judge automation, the
Dashboard, API, event bus, and manager-facing MCP tools. It does not contain an
interactive manager or manager sandbox. The Dashboard includes experiment
conversations.

## Architecture

- `inventory_arena/agent/`: the isolated DeepAgents judge, its prompt, model, and middleware.
- `inventory_arena/services/`: experiment, subagent, judge-inbox, API, MCP, registry, and event-bus boundaries.
- `inventory_arena/cli/`: Click commands for Arena operation, project initialization, diagnostics, and configuration.
- `inventory_arena/project_template/`: repository guidance, skills, and agent-specific MCP configuration installed into projects.
- `tests/`: focused unit and service tests.

External managers connect to Arena through `/mcp`. The repository-installed
`inventory-agent-manager` skill owns the manager contract. Developer agents run
as managed ACP subprocesses. Evaluation runs through the built-in process
backend in `SubagentService`, which launches the configured project runner with
the experiment's absolute run directory as its only appended argument. Its
backend, request/result models, and validation live together in
`services/subagents/backends/evaluation/`. Arena
infers the final candidate at `<experiment.run_dir_path>/policy-bundle`, hashes
that folder and the project's root `evaluation/` directory, and validates a
generic receipt. Prior `policy-bundle/eval/` outputs and caches are excluded.
The handoff must be a real directory containing regular files and real
subdirectories. Reject symlinks in its path or contents, including links whose
targets are inside the project. Export or copy final inference files into the
handoff so Git and Git LFS can track their contents. Historical receipts remain
accessible through their persisted canonical paths.
Project scripts own tool-specific schemas, commands, and remote execution;
Inventory Lab is the default adapter. Keep Lab imports and CLI construction out
of Arena services. Do not introduce an evaluator agent or route evaluation through ACP.
Keep shared evaluation settings in `evaluation/run.sh`; dispatch supplies only
the experiment ID and `subagent="evaluator"`. The launcher receives attempt
identity, input digest, and output path through internal environment variables.
The default Inventory Lab adapter retains effective settings, native results,
and a receipt with input hashes under `policy-bundle/eval/<request-id>/` for each
attempt. Other tools own their candidate contents and artifact schemas. Do not accept
per-experiment candidate paths, scenario, protocol, or runtime settings.

Each experiment owns a public conversation containing user messages, worker
final responses, and judge replies. Pass a saved copy of that history to each
worker and the judge. Evaluation accepts the same history and ignores it;
the configured process request alone controls execution.

The judge is isolated from unrelated manager conversations. It reviews completed
jobs, reads experiment artifacts, and calls one lifecycle tool through Arena's
restricted `/mcp-judge/` endpoint. MCP middleware enforces the judge inbox's
allowance of one successful lifecycle action per active review, including
developer and evaluator dispatch. The inbox queues work and persists recovery
boundaries.

Services backed by registries must keep those registries private. Other
components use service methods. Services that own durable or external work
must provide explicit startup, reconciliation, and shutdown behavior.

Dispatch experiment subagents with an experiment ID, run directory, source
directory, and conversation history. Supply report and plan paths when available.
Persist paths in the job metadata and a history snapshot on the job; each
backend's `invoke(job)` builds its instructions or executes its saved request.
The experiment service owns conversation, lifecycle changes, and evidence
persistence. Dispatch must return without an
await after scheduling so the experiment service can save the accepted job's
evaluation pointer, metrics, and status together before the backend starts.
Cancel pending work if that save fails. After a restart, interrupt unsubmitted
experiment jobs so the judge can decide whether to retry; their saved jobs may
predate the experiment update. Queue completion events until the judge is ready.

## Local Development

Run from the repository root:

```bash
uv sync --directory inventory-arena --extra dev
uv run --directory inventory-arena python -m ruff check inventory_arena tests
uv run --directory inventory-arena python -m mypy inventory_arena
uv run --directory inventory-arena python -m pytest
```

Use focused tests while iterating.

## Working Rules

- Keep orchestration services in `inventory-arena/` and simulator semantics in `inventory-lab/`.
- Route experiment and subagent state changes through their owning services.
- Route external worker execution through `SubagentService`.
- Keep the event bus decoupled: publishers report lifecycle changes and consumers decide how to react.
- Update focused tests and documentation when changing public commands, configuration, MCP tools, service behavior, or project initialization.
