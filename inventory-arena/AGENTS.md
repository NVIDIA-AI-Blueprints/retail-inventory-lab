# AGENTS.md

Guidance for coding agents working in `inventory-arena/`.

The package provides Arena, the service runtime used by external manager
agents. Arena owns experiment and subagent services, automatic experiment
progression, the managed judge, the Dashboard, API, event bus, and
manager-facing MCP tools. It does not contain an interactive manager, manager
sandbox, or embedded model client. The Dashboard includes experiment
conversations.

## Architecture

- `inventory_arena/services/`: experiment (including progression), subagent (including the isolated judge runs and steering), API, MCP, registry, and event-bus boundaries.
- `inventory_arena/cli/`: Click commands for Arena operation, project initialization, diagnostics, and configuration.
- `inventory_arena/project_template/`: repository guidance, skills, and agent-specific MCP configuration installed into projects.
- `tests/`: focused unit and service tests.

External managers connect to Arena through `/mcp`. The repository-installed
`inventory-agent-manager` skill owns the manager contract. Developer and judge
agents run as managed ACP subprocesses. Evaluation runs through the built-in process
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

The judge is the `subagents.judge` ACP subagent, by default Codex in its
`read-only` session mode with the `deny` permission policy. It reviews only
valid evaluations and is isolated from unrelated manager conversations. Each
review gets a fresh session in a new private working directory under
`<AGENT_ROOT>/judge-sessions` (mode `0700`; Arena warns when that root lies
inside the project, `/tmp`, or `$TMPDIR`), whose instruction files such as
`AGENTS.md` its assignment treats as untrusted. It reaches Arena only through
`/mcp-judge/`, which `SubagentService` injects as the
`arena_judge` HTTP MCP server with a per-run `X-Arena-Judge-Token` credential
held in memory. The job is saved before `session/new` so the credential
resolves during MCP startup; the credential, session, and directory end with
the run, at shutdown, or at reconciliation. Under `deny`, the ACP client
approves only calls to Arena's injected MCP tools and declines other requests,
re-prompting at most twice when a decline ends the turn. The judge reads artifacts by absolute path
and calls one lifecycle tool. `ExperimentService` accepts one action from the
experiment's current, running review and records `judge_action` in the same
registry write as the transition. Judge runs never resume or continue.

`ExperimentService` owns automatic progression. It handles `JobEnd` and
`JobCancelled` for the experiment's current run under the per-experiment lock,
after re-reading the record, and ignores superseded runs, older generations,
and blocked or terminal experiments. Completed development dispatches the
evaluator. A valid evaluation stores provisional metrics, moves to `JUDGE`, and
dispatches the judge. Failed evaluations return to the developer up to 3 times
per generation, judge send-backs are limited to 3, and a judge run without an
action is automatically rerun once per generation before the stage blocks.
Other failures, interruptions, user cancellations, and dispatch errors block
the stage until `retry_experiment` or a manual action. Runs that Arena stops
for a lifecycle action are saved as `superseded` and never drive progression.
Manual actions stop a running judge first; when a manual action's own run then
cannot start, Judge is blocked with a review retry. A retry that cannot start
its run replaces the block's reason with the failure. Progression waits while
a steering delivery to the ended run is `pending`. `finish_experiment` takes no metrics: it promotes
the provisional metrics of a valid evaluation pending review, so a manager may
finish without the judge.

Live steering stays in the owning services: `ExperimentService.steer` records
the user message, and `SubagentService` saves a delivery record on the job
before sending `_session/steering`, only when the run's current ACP connection
advertises support. The message records the run's role as its `recipient`.
Never resend a message or silently fall back to cancelling the turn;
`stop_and_send` is the explicit alternative and stops the run as superseded.
A `startedNewTurn` outcome blocks the run's stage and keeps its thread busy
until `stop_subagent` stops it. The evaluation process cannot be steered.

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
experiment jobs, whose saved jobs may predate the experiment update, and judge
runs, whose sessions ended with the process. Start the subagent service, the
experiment service, and the API in that order, then enable progression and
schedule a startup scan of experiments whose current run already ended without
awaiting it. `/ready` means the API serves and progression is enabled. Disable
progression before stopping services on shutdown.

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
