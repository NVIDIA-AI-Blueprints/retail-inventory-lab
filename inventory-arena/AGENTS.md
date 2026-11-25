# AGENTS.md

Guidance for coding agents working in `inventory-arena/`.

The package provides Arena, the service runtime used by external manager
agents. Arena owns experiment and subagent services, the stage pipeline, the
Dashboard, API, event bus, and the manager and judge MCP endpoints. It does not
contain an interactive manager, an embedded agent, or a manager sandbox. The
Dashboard includes experiment conversations.

## Architecture

- `inventory_arena/services/`: experiment (with the stage pipeline), subagent (with its backends), API, MCP, registry, and event-bus boundaries.
- `inventory_arena/cli/`: Click commands for Arena operation, project initialization, diagnostics, and configuration.
- `inventory_arena/project_template/`: repository guidance, skills, and agent-specific MCP configuration installed into projects.
- `tests/`: focused unit and service tests.

Every Board column is a stage in `STAGES` in `services/experiments/service.py`.
Develop runs the `subagents.developer` entry, Evaluate runs `evaluator`, and
Judge runs `judge`. When an experiment's current run ends, one completion
handler applies its stage's rule; completions of other runs are ignored.
`ExperimentService.move` is the only way to change columns, for the manager,
the judge, REST, and Dashboard drops alike, and `block` holds an agent stage.
Keep stage behavior in that table and its handler. Do not add per-stage
transition code, branch on subagent names, or check backend classes outside the
backend factory; agent-specific behavior belongs in configuration such as
`isolated`, `arena_mcp`, `permission_policy`, and `session_mode`.

Every backend implements the same protocol. `prepare_prompt` saves a new job's
prompt from the shared inputs, and `invoke(job)` returns a turn result with its
state, response, and metrics. Only the evaluation process backend returns
metrics; configuration requires `subagents.evaluator` to use the `process` type
and forbids it for every other entry.

External managers connect to Arena through `/mcp`. The repository-installed
`inventory-agent-manager` skill owns the manager contract. Developer and judge
agents run as managed ACP subprocesses. Evaluation runs through the built-in
process backend in `SubagentService`, which launches the configured project
runner from its project root with absolute run and source directories as its
two appended arguments. They are also available as `ARENA_RUN_DIR` and
`ARENA_SRC_DIR`; `ARENA_EVALUATION_REQUEST_ID` identifies the attempt. The
backend owns process execution, cancellation, logging, and recovery. Stdout is
the final worker message; stderr is its log. It must not inspect, validate, or
hash tool inputs.

Project scripts own candidate layouts, input validation and hashes, shared
settings, result files, and remote execution. The default Inventory Lab scripts
use `<experiment.run_dir_path>/policy-bundle`, require real files and directories
without symlinks, and exclude prior eval outputs and caches from input hashes.
They retain effective settings, detailed results, and `evaluation.json` under
`policy-bundle/eval/<request-id>/`, and print that JSON as their final response.
Custom tools can use other input and output layouts. Keep Lab imports and CLI
construction out of Arena services. Do not introduce an evaluator agent or
route evaluation through ACP; shared settings belong in `evaluation/run.sh`.
The evaluation backend accepts a final response only with `status: complete`,
the attempt's `request_id`, and finite numeric metrics, and the experiment
service checks them against the metric catalog, leaving input validation and
provenance to the project runner.

Each experiment owns a public conversation containing user messages, worker
final responses, judge replies, and Arena notices (author `arena`). Keep one
thread per experiment and resumable worker, including after cancelled, failed,
and interrupted turns. Replay the last turn's input when delivery was not
confirmed by successful completion. Fresh agent threads, including every judge
run, receive recent history within a 40,000-character budget, retaining the
latest user instruction where possible. Full history remains available through
paginated conversation reads. Evaluation accepts history and ignores it; the
configured process request alone controls execution.

The judge is an ACP agent configured under `subagents.judge` with
`isolated: true` and `arena_mcp: judge`. Each run gets a fresh session in a
private directory under `<AGENT_ROOT>/judge-sessions`, released and deleted
when the run ends and never resumed. It reaches `/mcp-judge/` with a per-run
credential that Arena keeps only as a SHA-256 hash in memory and revokes at the
end of the run. The endpoint's HTTP gate rejects requests without a live
credential, FastMCP middleware binds the run and its experiment, and the
experiment service accepts a move or block only from the experiment's current
run. Under every policy, approve calls to MCP servers that Arena injected once,
never with a persistent option. Under `deny`, decline other requests and
re-prompt at most twice when a decline ends the turn. Keep the judge isolated
from manager conversations and the project's agent configuration.

Services backed by registries must keep those registries private. Other
components use service methods. Services that own durable or external work
must provide explicit startup, reconciliation, and shutdown behavior.

Dispatch experiment subagents with an experiment ID, run directory, source
directory, conversation history, and the stage in launch metadata. Supply
report and plan paths when available. Persist paths in the job metadata and a
history snapshot on the job; each backend's `invoke(job)` builds the stage's
instructions or executes its saved request. The experiment service owns
conversation, lifecycle changes, and evidence persistence. Dispatch must
return without an await after scheduling so the experiment service can save
the run as the experiment's current run before the backend starts. Stop the
run if that save fails. After a restart, interrupt unsubmitted experiment jobs,
whose saved jobs may predate the experiment update. Once the API serves, the
startup scan applies each stage's rule to experiments whose current run ended.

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
