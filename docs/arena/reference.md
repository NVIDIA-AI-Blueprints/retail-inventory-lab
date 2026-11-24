# Arena Reference

## CLI Commands

| Command | Purpose |
| --- | --- |
| `inventory-arena run` | Start services, automatic experiment progression, Dashboard, and MCP in the foreground. |
| `inventory-arena start` | Start Arena as a detached process for the current project. |
| `inventory-arena restart` | Stop and replace the project's detached Arena process, or start it when stopped. |
| `inventory-arena stop` | Stop the project's detached Arena process. |
| `inventory-arena logs [--tail N] [-f]` | Show recent Arena entries from `arena.log`, or follow new entries. |
| `inventory-arena edit config` | Create, edit, and validate the active YAML configuration. |
| `inventory-arena edit secrets` | Create, edit, and validate the active dotenv file. |
| `inventory-arena project init AGENT_TYPE... [PATH]` | Initialize a project with selected manager MCP configurations and Inventory Lab evaluation scripts. |
| `inventory-arena project update` | Reinstall bundled guidance, add a missing evaluation runner, and verify detected harness MCP configuration. |
| `inventory-arena project status [--json]` | Print a static experiment kanban snapshot. |
| `inventory-arena status [--json]` | Inspect the running API and show Dashboard and log locations. |

Use `inventory-arena COMMAND --help` for command-specific options.

## Configuration

Configuration is strictly validated. Unknown fields and missing required fields
are errors. Use `inventory-arena edit config` to edit the active YAML safely.
The following example uses a custom two-metric catalog; omit `experiments` to
use the default Inventory Lab metrics.

```yaml
experiments:
  metric_catalog:
    metrics:
      - key: mean_total_cost
        label: Mean total cost
        format: number
        minimum: 0
        direction: minimize
        display_order: 0
        leaderboard_priority: 1
      - key: mean_fill_rate_percentage
        label: Mean fill rate
        format: percentage
        minimum: 0
        maximum: 100
        direction: maximize
        display_order: 1
        leaderboard_priority: 2
evaluation:
  runner: [bash, evaluation/run.sh]
api:
  host: 127.0.0.1
  port: 57341
logging:
  max_bytes: 10485760
  backup_count: 5
subagents:
  max_concurrent: 4
  developer_description: ACP-compatible coding agent for implementation, debugging, tests, and repository changes.
  developer:
    type: codex
  # Omit judge to use the default read-only Codex judge; see Judge Subagent.
```

### Configuration fields

- The root `judge:` section of earlier releases, which configured an embedded
  model endpoint, was removed without a compatibility path. A configuration
  that still contains it fails validation: delete the section and configure
  the judge, if needed, under [`subagents.judge`](#judge-subagent).
- `experiments` (optional): configures the metric catalog used to validate,
  persist, rank, and display experiment results. `metric_catalog.metrics` is an
  ordered list of definitions. Omitting `experiments` uses the five Inventory
  Lab metrics; set `metrics: []` to disable result metrics. Configured keys must
  be present in the evaluator receipt; configuring a key does not add a metric
  calculation to the project's evaluation tool.
- Each metric requires a lowercase underscore-separated `key`, human-readable
  `label`, `format` (`number` or `percentage`), `direction` (`minimize`,
  `maximize`, or `none`), and unique nonnegative `display_order`. Optional
  fields are `description`, `unit`, `minimum`, `maximum`, and a unique positive
  `leaderboard_priority`. A nonempty catalog requires exactly one priority `1`
  metric. Percentage metrics require bounds within `0` through `100`, cannot
  specify a unit, and store percentage points rather than fractions.
- `evaluation` (optional): `runner` is a nonempty command argument list that
  defaults to `[bash, evaluation/run.sh]`. Arena appends the absolute experiment
  run and source directory paths, in that order. Project initialization installs the default
  script in the root `evaluation/` directory. Shared evaluation settings are
  constants in that script, passed to its adapter as CLI flags; no separate
  evaluator config file is needed. See the [runner contract](#evaluation-runner).
- `api` (optional): `host` defaults to `127.0.0.1` and `port` defaults to
  `57341`. The service hosts the Dashboard, experiment API, health and readiness
  checks, SSE event stream, manager-facing FastMCP tools at `/mcp`, and the
  [judge endpoint](#judge-endpoint) at `/mcp-judge/`. Judge sessions reach it
  at this host and port, through `127.0.0.1` when `host` is `0.0.0.0` and
  through `[::1]` when it is `::` or `[::]`. Keep the configured port and your manager's MCP URL aligned.
  Only `/mcp-judge/` requires a credential; `/mcp`, the REST API, and the
  Dashboard are unauthenticated. Binding a non-loopback host such as `0.0.0.0`
  therefore exposes unauthenticated mutation tools, so restrict access at the
  network boundary.
- `logging` (optional): `max_bytes` defaults to 10 MiB per active file and
  `backup_count` defaults to `5`. Rotation uses a process-safe file lock.
- `subagents` (required): `developer` is required and supports `codex`,
  `claude-code`, or custom `acp` backends. `judge` is optional, accepts the same
  backend types, and defaults to the read-only Codex block described under
  [Judge Subagent](#judge-subagent). `developer_description` and
  `judge_description` are optional. `max_concurrent` defaults to `4` and limits
  running jobs of every role together, including judge reviews and evaluation
  processes. The evaluation stage uses Arena's built-in process backend,
  separately configured by `evaluation`.
- A custom ACP subagent requires `type: acp` and `command`. Optional fields are
  `args: []`, `env: []`, `model: null`, `model_config_id: model`, `session_mode: null`, and
  `resumable: true`. `session_mode` must be a mode that the adapter advertises.
  `permission_policy` defaults to `allow_once`, which approves each request
  once. `ask` routes requests to the Dashboard. `deny` declines each request
  with the agent's one-time reject option, preferring one that lets the turn
  continue without the action. If the agent still ends its turn after a
  decline, Arena asks it on the same session to continue with read-only access,
  at most twice, and then fails the run. Under every policy, Arena approves
  once each call to a tool of an MCP server that it added to the session
  itself, such as the judge's `arena_judge` server, when the agent marks the
  request as an MCP tool approval, as Codex does.
- A `codex` or `claude-code` subagent may set `type`, optional `model`, and
  optional `permission_policy`. Their command, arguments, environment, model
  option ID, session mode (`agent` for Codex, `auto` for Claude Code), and
  resumability are fixed by Inventory Agent. A preset rejects overrides of
  those fields and prints an equivalent custom `acp` block to edit instead.
  Both presets default to `ask`: a running tool request pauses until the user
  selects one of the ACP adapter's choices in the Dashboard subagent-job dialog.
  The job reports `WAITING` while that choice is pending, then returns to
  `RUNNING` after the permission is resolved.
- Arena passes an ACP subagent only `PATH`, `HOME`, `SHELL`, `USER`, `TMPDIR`,
  `AGENT_ROOT`, and the variables named in its `env` list, plus
  `INITIAL_AGENT_MODE` set to the configured `session_mode` when one is set, so
  adapters that read it start sessions in that mode. Arena loads its
  secrets file into its own environment at startup, so listed secrets come
  from that file or from the environment that started Arena.

The executable schema and defaults live in
[`inventory-arena/inventory_arena/config.py`](../../inventory-arena/inventory_arena/config.py).

## Judge Subagent

The judge reviews each valid evaluation before its metrics become official. It
is an Arena-managed ACP subagent configured under `subagents.judge` with the
same fields as a developer block. Without that block, Arena uses:

```yaml
subagents:
  judge:
    type: acp
    command: npx
    args: [-y, "@agentclientprotocol/codex-acp@2.9.0"]
    env: [OPENAI_API_KEY]
    session_mode: read-only
    permission_policy: deny
    resumable: false
```

The adapter version is pinned because the `deny` policy's answers to its
permission options were verified for that release. Write the whole block to
change any setting, for example to add `model:` with a value that the adapter
offers. Keep `session_mode: read-only` and `permission_policy: deny` unless the
judge should be able to change files or run commands that need approval. The
`codex` and `claude-code` presets are accepted but are not read-only: they use
their developer session modes and route permission requests to the Dashboard.

Each review is a separate run:

- It starts a new session, never a resumed one, whose working directory is a
  new, empty directory under `<AGENT_ROOT>/judge-sessions` (by default
  `~/.inventory-agent/judge-sessions`). Arena creates that root with mode
  `0700` and deletes each run's directory when the run ends, at shutdown, or at
  the next startup. Arena logs a warning at startup if the root lies inside the
  project, `/tmp`, or `$TMPDIR`, where agents' sandboxes can usually write
  files; set `AGENT_ROOT` to a private directory outside them. The agent
  therefore does not load the project's `AGENTS.md` or project MCP
  configuration, and its assignment tells it to treat any instruction files it
  finds in its working directory, such as `AGENTS.md`, as untrusted. The
  assignment names the plan, report, run directory, policy bundle, evaluation
  receipt and log, and `evaluation/` sources by absolute path.
- Arena adds an HTTP MCP server named `arena_judge` to the session. It points
  at the [judge endpoint](#judge-endpoint) and carries the run's credential.
  The adapter must advertise HTTP MCP servers; otherwise the review cannot
  start and the Judge stage is blocked.
- The review must call exactly one lifecycle tool. Its final message joins the
  experiment conversation.

The default judge receives `OPENAI_API_KEY`. Add it with
`inventory-arena edit secrets`, entering the value in the editor; never place a
secret in `config.yaml`, a command argument, or chat:

```dotenv
OPENAI_API_KEY=
```

Because Arena passes `HOME` through, user-level Codex configuration and
credentials under `~/.codex` also apply to judge sessions, including MCP
servers such as `codex_apps`. Under `deny`, Arena declines their approval
requests, but tools that need no approval stay available to the judge. Review
that configuration with the judge's access in mind.

The configuration editor validates only the schema. A valid evaluation that
reaches the judge is the end-to-end check of the adapter, credentials, and
model. A review that cannot start or fails blocks the Judge stage; see
[recovery](operations.md#permissions-and-recovery).

## Paths and Environment Variables

| Variable | Default or purpose |
| --- | --- |
| `AGENT_ROOT` | `~/.inventory-agent`; global configuration, secrets, logs, and machine-local PID metadata |
| `AGENT_CONFIG` | `$AGENT_ROOT/config.yaml` |
| `AGENT_ENV_FILE` | `$AGENT_ROOT/.env` |
| `AGENT_LOGS` | `$AGENT_ROOT/logs` |
| `AGENT_EXPERIMENT_STORE` | Override experiment registry location |
| `AGENT_SUBAGENT_STORE` | Override subagent registry location |

Project state lives in `<project-root>/.arena/`, with `experiments/` and
`subagents/` directories; run activity logs are in `subagents/activity/`.
Earlier releases also kept a `judge_inbox/` directory, which Arena no longer
reads; delete it when convenient. `AGENT_JUDGE_INBOX_STORE` has no effect.
Arena searches the current directory and its
parents for the nearest `.arena/`; the containing directory is the project root.
Commands run inside a project's subdirectories use that same project.
Discovery never searches child directories.

Machine-local PID metadata stays at
`$AGENT_ROOT/projects/<repo-key>/arena.pid`. The key combines the checkout name
with a hash of its resolved absolute path. Moving a checkout preserves its
`.arena/` state and relative artifact references, but changes its PID key.

Experiment artifact paths and cached response paths are stored and exposed
relative to the project root. Absolute artifact paths inside that root are
normalized; relative paths are interpreted from the project root, not the
process working directory. Traversal and symlinks resolving outside the root are rejected,
including for response-cache directories. Free-form prompt and response text
is not rewritten.

## Project Initialization

```text
inventory-arena project init AGENT_TYPE... [PATH]
```

Leading arguments select one or more coding-agent MCP configurations. Supported values
are `codex`, `claude-code`, `dcode`, `opencode`, `zed`, `cursor`, `gemini-cli`,
and `vscode-copilot`. The path defaults to `.`. The command requires uv, Git,
and Node.js/npm (`npx`). It creates a standalone, non-package Python project with
`pyproject.toml`. Dependency installation creates `.venv` and `uv.lock`.
It also creates `.arena/.gitkeep`, so an initialized project stays discoverable
after committing and cloning it, even before it has experiment records.
Initialization installs `inventory-lab` from the
canonical remote Git repository without installing the generated project,
parent workspace members, or local folders.
Run project Python commands through `uv run` and keep shared dependencies in
the generated `pyproject.toml`. Projects include the
`inventory-agent-manager`, `inventory-policy-development`, `python-development`,
`run-slurm-cluster`, and `sequential-decision-analytics` skills under
`.agents/skills/`. The manager contract and its Arena lifecycle reference live
in `inventory-agent-manager`; the generated `AGENTS.md` defaults unspecified
sessions to that manager skill while keeping the detailed contract out of
always-loaded guidance.

Initialization installs `evaluation/run.sh`, the Inventory Lab adapter,
and `evaluation/evaluation_contract.py`. The adapter is
`evaluation/evaluate_inventory_lab.py`, with a shared `evaluation/protocol.yaml`.
Its default protocol has 90 warmup days and 365 measurement days, for a 455-day
horizon. To use another tool, edit the installed `evaluation/` files and
configure an appropriate metric catalog afterward.
See [evaluation runners](evaluation-runners.md) for the installed files and customization guidance.
Customize the runner for your execution environment, or configure
`evaluation.runner` to invoke another command. Init
preserves existing evaluation files. `project update` adds missing files under
`evaluation/` and preserves existing scripts and settings, including files from
the older layout. It does not delete those files or migrate custom commands or
`evaluation.runner` overrides; update them explicitly when adopting this layout.

Initialization also installs six NVIDIA cuOpt workflow skills directly from
[NVIDIA/cuopt](https://github.com/NVIDIA/cuopt/tree/main/skills) using
`npx --yes skills@latest add NVIDIA/cuopt --skill ... --agent universal --yes`.
The skills cover installation, multi-objective exploration, numerical optimization
APIs and formulation, routing, and server APIs. Installation always targets the
shared `.agents/skills/` directory, regardless of the selected manager. Only
`claude-code` gets `.claude/skills -> ../.agents/skills` for native discovery;
`dcode` needs no Claude mapping. Existing conflicting paths are preserved and
reported as errors. No cuOpt skill contents are bundled in Inventory Agent.
Network access to npm and GitHub is required. An installer failure stops init
before staging or committing files. Run `npx skills update` from the generated
project to refresh installed upstream skills.

Initialization is additive and idempotent. It preserves existing files, merges
missing entries into valid JSON client configuration, appends a missing Arena
server to Codex TOML, and skips `uv init` when `pyproject.toml` already exists.
It also runs `uv add` to ensure the remote `inventory-lab`
dependency is present and reruns the upstream cuOpt skills installer. An existing `.gitignore`
is left unchanged; when absent, the packaged default is created.
An existing `AGENTS.md` is also left unchanged; when absent,
the packaged shared project guidance is created. Existing conflicting values are
preserved.

Without an existing `.git`, the command creates the project folders and selected
manager configuration and initializes a `main` branch. For a new or empty directory, it
stages the generated files and creates the first commit when Git user name and
email are configured; otherwise, it warns and leaves the files staged without
changing Git configuration. The
warning includes project-scoped commands for setting the missing values and
creating the commit. In a populated directory without `.git`, it preserves and
leaves all files unstaged for review. With an existing `.git`, it merges the
project files but runs no Git commands. Open the project with the selected
external manager; the generated repository configuration points that manager
at Arena's MCP endpoint.

## MCP Tools

External managers connect through the project-installed MCP configuration.
Arena must be running before the manager calls its tools. A typical client
entry is:

```json
{
  "mcpServers": {
    "arena": {
      "url": "http://127.0.0.1:57341/mcp"
    }
  }
}
```

The endpoint exposes experiment queries and mutations, metric definitions,
subagent activity and permissions, stage blocks and retries, and messages to
running agents. Call `list_experiment_metrics` to discover the configured
catalog. Use `list_pending_subagent_permissions` and
`resolve_subagent_permission` for the user's selected permission option. Query
and mutation tools retain `query` and `mutation` tags. Expected domain errors
return MCP tool errors.

| Area | Tools |
| --- | --- |
| Experiment queries | `list_experiments`, `list_experiment_metrics`, `get_experiment`, `get_experiment_activity`, `get_experiment_messages` |
| Experiment records | `create_experiment`, `update_experiment`, `add_experiment_message`, `delete_experiment` |
| Lifecycle | `dispatch_experiment`, `continue_experiment_job`, `pause_experiment`, `restart_experiment`, `cancel_experiment`, `finish_experiment`, `block_experiment`, `retry_experiment` |
| Running agents | `steer_subagent`, `stop_and_send_subagent`, `stop_subagent` |
| Subagents | `list_subagents`, `get_subagent_status`, `get_subagent_job`, `list_subagent_jobs`, `list_pending_subagent_permissions`, `resolve_subagent_permission` |

The judge inbox tools `list_blocked_judge_items` and `resume_judge_item` were
removed; use `block_experiment` and `retry_experiment`. `finish_experiment` now
takes only `experiment_id`. `project init` and `project update` add current
tool names to supported harness permission settings without removing entries,
so an existing project may keep approvals for the removed tools. They no longer
match any tool and can be deleted.

### Dispatch experiment work

`dispatch_experiment` selects the worker role for a linked experiment job:

| Argument | Meaning |
| --- | --- |
| `experiment_id` | Existing experiment identifier. |
| `subagent` | Required role: `developer` or `evaluator`. |
| `message` | Optional message to append to the experiment conversation before dispatch. |
| `message_id` | Optional stable ID for the request. Repeating it returns the job it started instead of dispatching again, unless that job was cancelled, failed, or interrupted. Reusing it with different text is rejected. |
| `thread_id` | Optional existing developer thread; must match the experiment's saved thread once assigned. Resumable workers reuse it automatically. Omit for `evaluator`. |

The saved conversation contains user messages, worker final responses, judge
replies, and Arena's notes, such as an evaluation error sent back to
development. A message sent to a running developer or judge, through steering
or stop and send, records that role as its `recipient`; agents see it in their
history as, for example, `user (to judge):`, and the Dashboard labels it
**User → Judge** or **User → Developer**. Each experiment keeps the same thread for a resumable worker,
including after cancellation, interruption, or failure. Dispatching while that
thread is active reports it as busy. A resumed worker receives only messages
not already supplied to that thread, excluding its own previous final response.
Messages saved while the worker was running are included in its next turn. After cancellation,
interruption, or failure, Arena also replays that turn's input because delivery
may not have completed. Fresh threads
receive recent history. Arena supplies at most 40,000 conversation characters
per invocation, preserving the latest user instruction and recent whole messages
where possible. An oversized instruction is explicitly truncated. The full
conversation remains available in the Dashboard. Evaluation ignores conversation
history and executes the configured project runner.

Use the read-only `get_experiment_messages(experiment_id, offset=0, limit=40000)`
tool to read omitted text. `offset` and `limit` count characters in the complete
attributed transcript, from oldest to newest; `limit` must be between 1 and
40,000. Responses contain `text`, `offset`, `next_offset`, and
`total_characters`. Follow `next_offset` until it is null. Character pages allow
reading even a single oversized message in full. The HTTP equivalent is
`GET /api/experiments/{experiment_id}/messages?offset=0&limit=40000`.
MCP experiment detail queries return bounded `conversation` text. Experiment
and job listings omit saved histories; activity queries omit duplicate job
histories and raw responses. Use `get_subagent_job` for an individual run's final
response and the paginated reader for the complete experiment conversation.

A manual dispatch clears a stage block and stops a running judge review as
superseded; see [progression](#progression-blocks-and-retries). The developer
role advances the experiment to `DEVELOP`. Its assignment must
include native development evaluation: smoke checks and, where applicable under
project guidance, a matched parent or baseline comparison at an appropriate
budget, using seeds separate from the reserved official protocol and clearly
labeling bounded checks. The developer
publishes the final candidate at `<run_dir_path>/policy-bundle/` and writes its
report before official evaluation starts. For Inventory Lab, this folder needs
`policy.py` exposing `load_policy(bundle_dir)`, plus its code, weights, and other
required assets. New folders need no authored manifest; legacy staged manifests
remain supported. Use real directories throughout the handoff's project-relative
path and contents, with regular files for every inference asset. Symlinks are
rejected even when their targets are inside the project. Export or copy the
selected files into this portable folder and stage them with the project's
Git LFS rules where applicable. Development must update this handoff before
completing; Arena does not infer the newest model from training outputs. When
the developer job completes, Arena dispatches the evaluator automatically.

The Dashboard uses `POST /api/experiments/{experiment_id}/dispatch` with the
same role arguments in its JSON body, omitting `experiment_id` from the body.
Successful requests return an `experiment`, `job`, and `message`. Invalid body
shapes return HTTP 422; missing experiments return 404, lifecycle conflicts
return 409, and unavailable worker backends return 503. Dispatch errors include
corrective details under `detail`.

Board moves to Develop or Evaluate dispatch that role; Evaluate does not accept
a Draft experiment. Moves to Draft call
`POST /api/experiments/{experiment_id}/restart`, which stops linked work and
starts a new generation: it clears the current evaluation, official and
provisional metrics, any block, and the send-back counters while preserving
files and job history. Moving to Fail calls the corresponding `/cancel`
endpoint. Moving to the current column does nothing. Judge and Success have no
manual drop action: Arena starts reviews, and Success requires a finish after
a valid evaluation.

### Evaluation

Arena dispatches the evaluator when a developer job completes. Call
`dispatch_experiment` with the `experiment_id` and `subagent="evaluator"` to
evaluate manually, for example after a block or to re-evaluate a finished
experiment. Dispatch advances the experiment to `EVALUATE` and launches the
official runner outside the developer job. Input paths and `thread_id` are not
evaluator arguments; an optional `message` is recorded in the conversation
without changing execution. The candidate is always
`<run_dir_path>/policy-bundle/`.

To re-evaluate a completed candidate, dispatch the evaluator directly from
`SUCCESS` or `FAIL`. Each attempt clears the official and provisional metrics,
gets a fresh ID and output directory, and preserves previous receipts and job
history. A valid result is reviewed again before its metrics become official,
and a failed one returns the experiment to development. No developer job or
restart is required. Active experiment work must finish first; `DRAFT`
candidates still require development before evaluation.

The default project adapter hashes the root `evaluation/` directory and policy
folder without interpreting tool-specific settings. Hash keys retain logical
project-relative filenames, and values identify the actual bytes read. The
top-level `policy-bundle/eval/` output tree is excluded,
as are `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, and `.cache`
directories and `.pyc`/`.pyo` files. A nested policy data folder named `eval`
remains an input. Candidate symlinks and aliases into generated output are
rejected. The native Inventory Lab loader's broader alias support does not
relax the default runner's portable handoff requirements.

Evaluation runs as code without an agent, model, or developer backend. It uses
the frozen candidate and writes artifacts without editing the report. Each
attempt writes `policy-bundle/eval/<request-id>/evaluation.json`.
The evaluation job returns the receipt JSON as its final message and retains the attempt details.

Changes to policy assets, evaluation code, shared settings, or protocol require
a fresh evaluation. Dispatch accepts no per-experiment scenario, horizon,
runtime, or protocol overrides.

### Progression, blocks, and retries

Arena advances an experiment when its current run ends:

| Run outcome | Arena action |
| --- | --- |
| Developer completes | Dispatch the evaluator. |
| Developer fails, is interrupted, or is cancelled by a user | Block Develop. |
| Evaluation is valid | Record its catalog metrics as provisional, move to `JUDGE`, and start a review. |
| Evaluation fails or is invalid | Return to the developer with the evaluation error, up to 3 times per generation; the next failure finishes the experiment as `FAIL` with the reason. |
| Evaluation is interrupted or cancelled by a user | Block Evaluate. |
| Judge ends after its lifecycle action | Nothing further; the action applied when the judge called it. |
| Judge ends without a lifecycle action | Rerun the review automatically, once per generation; after that, block Judge. |
| Judge fails, is interrupted, or is cancelled by a user | Block Judge. |

An evaluation is valid when the evaluator job is `DONE` and its JSON response
has `status: complete`, the attempt's `request_id`, and every configured catalog
metric as a finite number within its bounds; other keys are ignored. The judge
may finish the experiment, cancel it as failed, block it, or send it back to the
developer with feedback. Send-backs resume the developer's session, up to 3 per
generation; a further send-back finishes the experiment as `FAIL` with the
feedback as its reason. Restart starts a new generation and resets these
counters. If Arena cannot start the next run, it blocks that stage instead.
Progression after a developer or judge run waits while a steering delivery to
that run is still `pending` and resumes when the delivery settles, including
as `unconfirmed` after the 30-second timeout or a restart. If a delivery's outcome is `startedNewTurn`,
Arena blocks the run's stage instead (Develop for a developer run, Judge for a
judge run) and keeps the agent's thread busy, refusing new runs on it, until
`stop_subagent` stops that thread.

`judge_action` records the lifecycle tool that the current review applied, its
`run_id`, `applied_at`, and `outcome`: `finished`, `cancelled`, `blocked`,
`sent_back`, or `failed` when a send-back had no allowance left and failed the
experiment. Records written before this field have no `outcome`. Experiment
listings report `is_judging` while the current review is running or waiting
and `is_review_queued` while it is still pending, for example behind
`subagents.max_concurrent`; the Dashboard shows **Review queued**.

Runs that Arena itself stops are recorded as superseded and never advance or
block the experiment. Stop and send supersedes the run it replaces, and a
manual dispatch, retry, continue, pause, restart, cancel, delete, or finish
supersedes a running review. When a manual dispatch or continue stops a running
review but its own run cannot start, Arena blocks Judge with a review retry so
the experiment is not left in Judge with nothing running.

`metrics` holds the official values used by the Leaderboard and metric views;
`provisional_metrics` holds the latest valid evaluation's values while they
await review. `finish_experiment(experiment_id)` takes no metrics. It requires
the `JUDGE` stage with a valid evaluation pending review, a nonempty report,
and no other active developer or evaluator job. It promotes the provisional
metrics, marks the experiment `SUCCESS`, and stops a running review, so a
manager may finish without waiting for the judge. Development measurements,
report prose, and receipts from failed runners never become official.
Developer and evaluator dispatch and restart clear both metric sets. Finishing
as `FAIL` clears official metrics and leaves provisional ones visible as
unapproved. Read `list_experiment_metrics` for configured keys and units.

`block_experiment(experiment_id, message)` holds the current Develop, Evaluate,
or Judge stage with an actionable reason. A block does not stop running work;
it suspends automatic progression until `retry_experiment(experiment_id)` or a
manual dispatch, continue, pause, restart, cancel, or finish clears it. A retry
dispatches the role that the blocked stage needs: an interrupted developer run
continues on its thread, other developer retries resume the developer's session
with the conversation, an evaluation retry runs a new attempt, and a Judge
retry starts a new review with a fresh action allowance. An optional
`expected_block_created_at`, the `created_at` of the block that the caller
reviewed, rejects the retry when the experiment has been blocked again since.
If the new run cannot start, Arena replaces the block's reason with that
failure. The HTTP equivalent, `POST /api/experiments/{experiment_id}/retry`,
accepts `expected_block_created_at` in an optional JSON body or as a query
parameter and returns the new job. It returns 404 for a missing experiment;
409 when the experiment is not blocked, the block changed, the worker thread is
busy, or the new run could not start, with a JSON `detail`; and 503 when the
agent backend is not connected or Arena is shutting down.

### Messages to running agents

`steer_subagent(run_id, message, message_id)` sends a message to the running
turn of a developer or judge run without stopping it. It works only while
`get_subagent_job` reports `steering_status.supported`: the run is the active
turn of an ACP session on the current agent connection, and that connection's
initialization advertises the pre-standard `_session/steering` extension. Arena
records the message in the experiment conversation and saves a delivery record
on the job before sending, and it asks the agent never to start a turn of its
own for the message. The record's `outcome` is:

| Outcome | Meaning |
| --- | --- |
| `pending` | Sent; the agent has not answered. |
| `injected` | The running agent accepted the message. This does not mean that it has read or followed it. |
| `promptRequired` | The turn had already ended; the message was not delivered to this run. |
| `failed` | Not delivered, with the reason. |
| `unconfirmed` | No answer within 30 seconds, a lost connection, or an Arena restart. Arena never resends; a later answer replaces this outcome. |
| `startedNewTurn` | The agent started a turn of its own, a protocol mismatch. Arena blocks the stage (Develop for a developer run, Judge for a judge run) and keeps the thread busy until `stop_subagent` stops it. |

Repeating a `message_id` returns the existing record without sending again.
Messages to one session are sent in order. A later resume of the same developer
thread omits messages that the agent accepted; messages that were not
delivered stay in the experiment conversation and reach the next run. Automatic
progression waits while a delivery is `pending`.

`stop_and_send_subagent(run_id, message, message_id)` is the explicit
alternative when steering is unavailable. It records the message, stops the
experiment's current developer or judge run as superseded, and dispatches the
same role: the developer resumes its thread with the message, and a judge is
replaced by a new review with a fresh action allowance, only while the stopped
review has not applied a lifecycle action. A judge replacement is not the
automatic rerun. Repeating the request returns the run that the first one
started. If the new run cannot start, Arena blocks the stage for a retry. The evaluation process accepts neither tool, and steering
never changes a role's permissions or what its stage must produce.

The HTTP equivalents are `POST /api/subagent-jobs/{run_id}/steer`, which
returns the delivery record, and `POST /api/subagent-jobs/{run_id}/stop-and-send`,
which returns `{"job": ...}` for the new run. Both take
`{"content": "...", "message_id": "..."}` and return 404 for an unknown run and
409 when the run cannot accept the request. An empty or missing field fails
schema validation with 422, and a whitespace-only field returns 400. When the
run ended after Arena recorded the message, steer's 409 detail ends with
`The message was added to the experiment conversation, so the next run
receives it.` Stop and send also returns 409 with a JSON `detail` when the new
run cannot start, and 503 when the agent backend is not connected or Arena is
shutting down.
`GET /api/subagent-jobs/{run_id}` includes `steering_status` with the reason
when steering is unavailable.

### Judge endpoint

Arena serves the judge's tools at `/mcp-judge/`. Every request must carry the
`X-Arena-Judge-Token` header of a live judge run; other requests receive HTTP
401, and OAuth discovery paths receive 404. Arena creates a random credential
for each review, keeps only its hash in memory, accepts it from just before the
review's session starts until the run ends, and revokes it at the run's end or
at shutdown. Credentials never survive a restart.

The endpoint offers `get_experiment`, `get_experiment_messages`,
`get_subagent_job`, and `list_experiment_metrics`, plus the lifecycle tools
`finish_experiment`, `cancel_experiment(reason)`,
`dispatch_experiment(subagent="developer", message)`, and
`block_experiment(message)`. Every tool is limited to the reviewed experiment,
and the judge cannot dispatch the evaluator. A lifecycle tool applies only for
the experiment's current, running review and only once per review; Arena
records the action in the same write as the transition. Manager tools at
`/mcp` remain unauthenticated, so keep `api.host` on loopback or restrict
network access.

### Health and readiness

`GET /health` reports `healthy` while the API serves requests. `GET /ready`
returns 200 with `ready` once the API serves both MCP endpoints and automatic
progression is enabled, and 503 with `not-ready` before that and during
shutdown. Readiness does not wait for agent processes, which start on demand.
`inventory-arena start`, `restart`, and `status` use both checks.

### Evaluation runner

Project initialization installs `evaluation/run.sh` and its project adapter.
The root `evaluation/` directory owns shared settings, protocol, commands, and
conversion into Arena's generic receipt. The Inventory Lab script keeps
`SCENARIO`, `HORIZON`, `DEVICE`, `NUM_ENVS`, `POLICY_SEED`, and `PROTOCOL` as
constants passed to its adapter as CLI flags. There is no separate evaluator
config file. Preserve a project's existing settings when changing its execution
location. Add SSH, transfers, or Slurm in this script as needed. To select a
different command, edit the active Arena configuration:

```yaml
evaluation:
  runner: [bash, evaluation/run.sh]
```

Restart Arena after configuration changes. Each dispatch records its command;
existing attempts keep that command. Avoid editing the evaluation program or
policy assets while an attempt is queued or running.

Arena starts the runner from the project root with two appended arguments:

```text
bash evaluation/run.sh ABSOLUTE_RUN_DIRECTORY ABSOLUTE_SRC_DIRECTORY
```

The same paths are available as `ARENA_RUN_DIR` and `ARENA_SRC_DIR`.
`ARENA_EVALUATION_REQUEST_ID` identifies this attempt. Arena does not locate
candidate files, validate their format, compute hashes, or choose result paths.
Those responsibilities belong to the project script.

Write progress to stderr and print one JSON object to stdout as the final
response. On a zero exit, Arena retains stdout unchanged as the evaluation job's
response and adds a success message with formatted JSON to the experiment chat.
On a nonzero exit, the response and chat message include the exit code and
captured stderr. Arena accepts an evaluation, and starts its review, only for a
successful job whose JSON response contains:

| Field | Meaning |
| --- | --- |
| `status` | `complete` for successful evaluation. |
| `request_id` | The supplied attempt ID. |
| `metrics` | Every configured metric key mapped to a finite JSON number within its bounds. |

Otherwise Arena returns the experiment to development with the error; see
[progression](#progression-blocks-and-retries).

Additional JSON fields are project-owned and remain in the saved job response.
Arena reads only `status`, `request_id`, and `metrics`. The default adapter also
includes `schema_version`, `result_path`, `input_hashes`, `artifacts`, and
`metadata`; their formats and validation belong to the runner.

The default `evaluation/evaluation_contract.py` helper locates `policy-bundle/`,
rejects symlinks, hashes policy and evaluation files, verifies they remain
unchanged during execution, and saves and prints `evaluation.json`. The Inventory
Lab adapter also writes `settings.json` and `native/` under
`policy-bundle/eval/<request-id>/`. These are editable project conventions.
SSH/Slurm staging, execution, collection, and cancellation belong in `run.sh`.
For remote execution, map both directory paths, preserve the attempt ID, collect
results locally, and forward only the final result JSON to stdout.

Arena saves stderr to `runs/<slug>/evaluation-<request-id>.log` and stdout to
`runs/<slug>/evaluation-<request-id>.response.txt`. It manages the local process
group and recovers saved responses after a recorded successful exit without
replaying the command. Remote runners own remote cancellation on `SIGTERM`;
Arena allows two seconds before killing its local process group. See
[recovery](operations.md#permissions-and-recovery) before a fresh attempt.

The [installed manager skill](../../inventory-arena/inventory_arena/project_template/.agents/skills/inventory-agent-manager/SKILL.md)
is the authoritative agent operating contract, including dispatch and recovery
procedures. Use services and MCP tools rather than editing registry files.
