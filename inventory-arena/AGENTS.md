# AGENTS.md

Guidance for coding agents working in `inventory-arena/`.

The package provides Arena, the service runtime used by external manager
agents. Arena owns experiment and subagent services, the stage pipeline, the
Dashboard, API, event bus, and the manager and judge MCP endpoints. It does not
contain an interactive manager, an embedded agent, or a manager sandbox. The
Dashboard includes experiment conversations.

## Architecture

- `inventory_arena/services/`: experiment (with the stage pipeline), subagent (with its backends), OpenShell sandbox, API, MCP, registry, and event-bus boundaries.
- `inventory_arena/cli/`: Click commands for Arena operation, project initialization, diagnostics, and configuration.
- `inventory_arena/project_template/`: repository guidance, skills, and agent-specific MCP configuration installed into projects.
- `tests/`: focused unit and service tests.

Every Board column is a stage in `STAGES` in `services/experiments/models.py`.
Develop runs the `subagents.developer` entry, Evaluate runs `evaluator`, and
Judge runs `judge`. When an experiment's current run ends, one completion
handler applies its stage's rule; completions of other runs are ignored.
`ExperimentService.move` is the only way to change columns, for the manager,
the judge, REST, and Dashboard drops alike, and `block` holds an agent stage.
Keep stage behavior in that table and its handler. Do not add per-stage
transition code, branch on subagent names, or check backend classes outside the
backend factory. What a column requires of its runs' sessions (read-only,
isolated, and an Arena MCP endpoint) belongs in the stage's `session`; what is
specific to an agent belongs in configuration such as `permission_policy`,
`session_mode`, and `read_only_mode`.

Every backend implements the same protocol. `prepare_prompt(launch_metadata)`
returns the prompt saved on a new job: agent backends save an empty prompt and
build their instructions from the saved job, and the evaluation backend saves
its request. `invoke(job)` returns a turn result with its state, response, and
metrics. Only the evaluation process backend returns metrics; configuration
requires `subagents.evaluator` to use the `process` type and forbids it for
every other entry. An ACP turn completes only on `end_turn`; `refusal`,
`max_tokens`, and `max_turn_requests` fail it with the stop reason and the
agent's last text, and `cancelled` cancels it.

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
and interrupted turns; when the agent cannot load that thread, a new session
that receives the bounded history replaces it. Replay the last turn's input
when delivery was not confirmed by successful completion. Fresh agent threads,
including every judge run, receive recent history within a 40,000-character
budget, retaining the latest user instruction where possible. Full history
remains available through paginated conversation reads. A user message is also
steered into the experiment's current run, through
`ExperimentService.send_message`, `SubagentService.steer_run`, and
`SubagentBackend.steer`, when that run's ACP connection advertised
`_meta.steering.supported` and its turn is running; every stage is steered
alike, and the evaluation process cannot be. Arena picks the run as it saves the
message, holds no lock while it waits for the agent, and sends nothing while a
move or block replaces the run. Steering is at most once and is never retried.
Arena sends no cancellation, but the adapter decides how a live message affects
the turn. An accepted message was taken by the adapter, not necessarily read,
so the next invocation still receives it in its history. A message that was not
delivered, whose delivery is unconfirmed, or that made the agent start a turn
Arena does not track adds an Arena notice. Evaluation accepts history and
ignores it; the configured process request alone controls execution.

When the `openshell` CLI is installed and `sandbox.enable` is not `false`, the
sandbox service (`services/sandbox/`) creates one long-lived
OpenShell sandbox per ACP subagent before the other services are built, and
gives each sandboxed subagent an executor that replaces
`asyncio.create_subprocess_exec` with `openshell sandbox exec`. Every ACP
backend starts one adapter process per session, on the host or in a sandbox. The project
is read-only in the sandbox; stage session options decide what else it may
write (`src/`, `configs/`, `runs/`, and the uv environment for a writing stage) and whether it
reaches `/mcp-judge/` on the API through `host.openshell.internal`. Where each subagent runs is
decided once, at startup: `auto` runs a subagent whose sandbox cannot be created
on the host with a warning, and `true` refuses its runs. Evaluation never runs
in a sandbox.

The judge is an ACP agent configured under `subagents.judge`, by default the
`codex` preset with `permission_policy: deny`. The Judge stage's session options
make each run read-only and isolated, with the judge endpoint. Each run gets a
fresh session in a
private directory, `<AGENT_ROOT>/projects/<repo-key>/sessions/judge/<run-id>`, released and deleted
before the run's end is recorded and never resumed. It reaches `/mcp-judge/` through an
injected MCP server with a per-run name, `arena_<endpoint>_<8 hex digits>`,
which the job records as `arena_mcp_server` in its launch metadata and the
judge assignment names. Its per-run credential is kept only as a SHA-256 hash
in memory and revoked at the end of the run. The endpoint's HTTP gate rejects
requests without a live credential, FastMCP middleware binds the run and its
experiment, and the experiment service accepts a move or block only from the
experiment's current run. Under every policy, approve calls to MCP servers that
Arena injected once, never with a persistent option. Under `deny`, decline
other requests and re-prompt at most twice when a decline ends the turn. Keep
the judge isolated from manager conversations and the project's agent
configuration.

Run credentials for injected Arena MCP endpoints are independent of session isolation.
The terminal assistant resumes a read-only project thread with the judge endpoint;
each run and setup retry gets a fresh credential, revoked when the attempt
fails or the run ends. Only isolated sessions are deleted. OpenShell restricts
both judge and assistant network access to `/mcp-judge/`.
The manager endpoint receives the same token header but does not require or validate it.

Services backed by registries must keep those registries private. Other
components use service methods. Services that own durable or external work
must provide explicit startup, reconciliation, and shutdown behavior.

Dispatch experiment subagents with an experiment ID, run directory, source
directory, conversation history, and the stage in launch metadata. Supply
report and plan paths when available. Persist paths in the job metadata and a
history snapshot on the job; each backend's `invoke(job)` builds the stage's
instructions or executes its saved request. The experiment service owns
conversation, lifecycle changes, and evidence persistence. It starts and stops
runs by calling `SubagentService.dispatch` and `stop_run` under the
experiment's lock; events only report changes, and `JobEnd` and `JobCancelled`
drive its completion handler. Dispatch only saves the job and schedules its
run, so the experiment service can save the run as the experiment's current
run before the run starts. Stop the run if that save fails. The runner owns a
run from start to end: it opens the session (new, resumed, or isolated),
invokes the backend, releases the session, and then records the ending.
The ACP backend reports setup errors with safe structured diagnostics. The
runner records those failures in attempt order and retries classified transient
failures up to three total attempts before a session is recorded or a turn
is submitted. It revokes each failed attempt's credential and removes any
isolated session directory before backoff.
`stop_run` records a cancellation only after the run's task has ended, so an
ended run never still uses its thread.

The completion handler applies the stage's success rule to `DONE`, unless the
result is rejected, and its failure rule to `FAIL`. It blocks
the stage on `CANCELLED` and reruns the stage without counter changes on
`INTERRUPTED`.
Only restart reconciliation produces `INTERRUPTED`: it interrupts every job
alive at restart, including unsubmitted jobs whose saved record may predate
the experiment update, unless the evaluation backend recovers an exited
process's result. Backend errors, including a lost adapter connection, fail
the run, and so does a session that cannot start; the failure rule then names
the cause, the first line of the run's response. A run that dispatch refuses
blocks its stage, and the move returns normally; when dispatch refuses because
Arena is shutting down, save the target stage without a run or block. Once the API serves, the startup scan applies
each stage's rule to experiments whose current run ended and starts agent
stages that have neither a current run nor a block. It also records the final
responses of runs that ended while Arena was stopped; while Arena runs, each
run's final response is recorded as the run ends, so reading a conversation
never writes it.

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
