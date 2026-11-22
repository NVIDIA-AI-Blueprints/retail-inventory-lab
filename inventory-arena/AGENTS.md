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
backend in `SubagentService`, which launches the configured project runner from
its project root with absolute run and source directories as its two appended
arguments. They are also available as `ARENA_RUN_DIR` and `ARENA_SRC_DIR`;
`ARENA_EVALUATION_REQUEST_ID` identifies the attempt. The backend owns process
execution, cancellation, logging, and recovery. Stdout is the final worker
message; stderr is its log. It must not inspect, validate, or hash tool inputs.

Project scripts own candidate layouts, input validation and hashes, shared
settings, result files, and remote execution. The default Inventory Lab scripts
use `<experiment.run_dir_path>/policy-bundle`, require real files and directories
without symlinks, and exclude prior eval outputs and caches from input hashes.
They retain effective settings, detailed results, and `evaluation.json` under
`policy-bundle/eval/<request-id>/`, and print that JSON as their final response.
Custom tools can use other input and output layouts. Keep Lab imports and CLI
construction out of Arena services. Do not introduce an evaluator agent or
route evaluation through ACP. Dispatch supplies the experiment ID and
`subagent="evaluator"`; shared settings belong in `evaluation/run.sh`.
The experiment service checks the completed job's JSON response and metric
values, leaving input validation and provenance to the project runner.

Each experiment owns a public conversation containing user messages, worker
final responses, and judge replies. Keep one thread per experiment and resumable
worker, including after cancelled, failed, and interrupted turns. Replay the
last turn's input when delivery was not confirmed by successful completion.
Fresh agent threads and the judge receive recent history within a
40,000-character budget, retaining the latest user instruction where possible.
Full history remains available through paginated conversation reads.
Evaluation accepts history and ignores it;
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
