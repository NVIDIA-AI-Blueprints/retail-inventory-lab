# Arena Reference

## CLI Commands

| Command | Purpose |
| --- | --- |
| `inventory-arena run` | Start services, the stage pipeline, Dashboard, and MCP in the foreground. |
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
The following example uses a custom two-metric catalog and spells out the
default evaluator and judge. Omit `experiments`, `subagents.evaluator`, or
`subagents.judge` to use their defaults.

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
api:
  host: 127.0.0.1
  port: 57341
logging:
  max_bytes: 10485760
  backup_count: 5
subagents:
  max_concurrent: 4
  developer:
    type: codex
  evaluator:
    type: process
    runner: [bash, evaluation/run.sh]
  judge:
    type: codex
    permission_policy: deny
```

### Configuration fields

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
- `api` (optional): `host` defaults to `127.0.0.1` and `port` defaults to
  `57341`. The service hosts the Dashboard, experiment API, health and readiness
  checks, SSE event stream, manager MCP tools at `/mcp`, and judge MCP tools at
  `/mcp-judge/`. Keep the configured port and your manager's MCP URL aligned.
  Binding a non-loopback host such as `0.0.0.0` also exposes unauthenticated
  manager tools, so restrict access at the network boundary.
- `logging` (optional): `max_bytes` defaults to 10 MiB per active file and
  `backup_count` defaults to `5`. Rotation uses a process-safe file lock.
- `subagents` (required): one entry for each agent stage, plus
  `max_concurrent`, the maximum number of subagent runs across all stages
  (default `4`).
  - `developer` (required) runs Develop with a `codex`, `claude-code`, or
    custom `acp` backend.
  - `evaluator` (optional) runs Evaluate with Arena's built-in `process`
    backend. `runner` is a nonempty command argument list that defaults to
    `[bash, evaluation/run.sh]`. Arena appends the absolute experiment run and
    source directory paths, in that order. Shared evaluation settings are
    constants in that script, passed to its adapter as CLI flags; no separate
    evaluator config file is needed. See the [runner contract](#evaluation-runner).
  - `judge` (optional) runs Judge with the same backend types as `developer`.
    It defaults to the read-only Codex judge shown above; see
    [judge subagent](#judge-subagent).
  - `evaluator` must use the `process` type, and no other entry may use it.
- `openshell` (optional, default `auto`): one switch for where the developer and
  judge run. `auto` (also when omitted) runs them in OpenShell sandboxes when
  they are configured and OpenShell works, and otherwise on the host. `true`
  requires sandboxes and refuses agent runs when one cannot be provided. `false`
  runs everything on the host. Evaluation always runs on the host. See
  [OpenShell sandboxes](#openshell-sandboxes).
- `sandbox` (optional): the settings for sandboxed runs. `image` (required to
  sandbox) names the agent image. `providers` lists the OpenShell providers
  attached for model access, at least one. `gpus` is `all` (default), `none`, or
  a count from 1 to 64. `gateway` names the OpenShell gateway, and defaults to
  the one the CLI selects. `listener_host` is `auto` (the Docker bridge
  address) or an IPv4 address of this host. `listener_port` is `0` (a free port
  at each start) or a fixed port.
- The root `judge:` and `evaluation:` sections and
  `subagents.developer_description` were removed without a compatibility path.
  Strict validation rejects them; move a custom evaluation `runner` to
  `subagents.evaluator`.

The executable schema and defaults live in
[`inventory-arena/inventory_arena/config.py`](../../inventory-arena/inventory_arena/config.py).

## Subagents

Each agent stage runs the `subagents` entry of the same name: Develop runs
`developer`, Evaluate runs `evaluator`, and Judge runs `judge`. Every run
receives the same inputs: the experiment ID, project root, plan, report, run
and source directories, the experiment conversation including any move
message, and the latest evaluation result when there is one. Agents also
receive their stage's instructions. A run ends with a response; only the evaluator also returns
metrics.

An ACP run completes only when the agent ends its turn normally (`end_turn`).
A turn that ends with `refusal`, `max_tokens`, or `max_turn_requests` fails
the run, and its response names the stop reason followed by the agent's last
text. A turn the agent ends as `cancelled` cancels the run. A lost agent
connection or another backend error fails the run; when the agent's process
has exited or lost its connection, Arena starts it again on the next request.
Arena allows 300 seconds for an agent process to start, enough for a first
`npx -y` download, and 60 seconds to create, load, or configure a session; a
turn has no time limit.

### ACP options

A custom ACP subagent requires `type: acp` and `command`. Optional fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `args` | `[]` | Command arguments. |
| `env` | `[]` | Environment variable names passed to the agent in addition to `PATH`, `HOME`, `SHELL`, `USER`, `TMPDIR`, and `AGENT_ROOT`. |
| `model` | `null` | Model selected for each session. |
| `model_config_id` | `model` | Session configuration option used to select the model. |
| `session_mode` | `null` | Agent-advertised mode selected for each session, also passed to the agent as `INITIAL_AGENT_MODE`. |
| `read_only_mode` | `null` | Agent-advertised mode selected for sessions of stages that must be read-only, such as Judge. Without one, those sessions use `session_mode`. |
| `permission_policy` | `allow_once` | How Arena answers the agent's permission requests. |
| `resumable` | `true` | Whether later runs of an experiment resume its session. |

The `codex` and `claude-code` presets fix the command, arguments, environment,
model option ID, session mode, and read-only mode (`read-only` for Codex,
`plan` for Claude Code), and are resumable. They may set `type`, `model`, and
`permission_policy` (default `ask`).

Permission policies:

- `ask`: the run reports `WAITING` until the user selects one of the adapter's
  options in the Dashboard job dialog or through `resolve_subagent_permission`,
  then returns to `RUNNING`.
- `allow_once`: Arena approves each request once.
- `deny`: Arena declines each request, choosing the option that lets the agent
  continue without the action when the agent offers one. If a decline ends the
  agent's turn, Arena asks it on the same session to continue with read-only
  access, at most twice; a turn that still ends that way fails.

Under every policy, Arena approves once each call to a tool of an MCP server
that Arena added to the session. Arena never selects a persistent option.

### Stage session requirements

A stage, not an agent's configuration, decides how its runs open their
sessions, so any agent configured for it meets the same requirements. Only
Judge sets them, and it sets all three:

- Read-only: the session runs in the agent's `read_only_mode`, or in its
  `session_mode` when it has none.
- Isolated: each run starts a fresh session whose working directory is a new
  private directory, `<AGENT_ROOT>/<subagent>-sessions/<run-id>/`, outside the
  project. Before Arena records how the run ended, it releases the session,
  deleting it where the agent supports that, and removes the directory;
  startup removes directories left by a crash. Isolated sessions are never
  resumed. The agent reads the project through the absolute paths in its
  prompt.
- Arena's judge endpoint: Arena adds `/mcp-judge/` to the isolated session.

The judge endpoint is added as an HTTP MCP server with a name unique to the run,
`arena_judge_<8 hex digits>`, so no server from the agent's own configuration
can take its place. The job records that name in its `launch_metadata` as
`arena_mcp_server`, and the judge assignment names it. The server carries an
`X-Arena-Token` credential that is valid only for that run. Arena keeps only the
credential's SHA-256 hash, in memory, and revokes it when the run's session is
released. The agent must advertise HTTP MCP support; otherwise its session
cannot start, the run fails, and the stage is blocked with that reason. For a wildcard `api.host`, the endpoint URL uses the
loopback address of the same family: `127.0.0.1` for `0.0.0.0`, `[::1]` for `::`.

### Judge subagent

The default `subagents.judge` is the `codex` preset with
`permission_policy: deny`, since nobody watches a review to answer permission
requests. The Judge stage runs it in Codex's `read-only` mode, in an isolated
session with Arena's judge endpoint. It receives `OPENAI_API_KEY` when that
variable is set in Arena's environment or secrets file; otherwise the adapter
can use an existing Codex login in `~/.codex`, since Arena passes `HOME` but not
`CODEX_HOME`. A `judge` entry replaces the whole default, so repeat the fields
you keep, for example to add a `model`.

Each judge run receives an integrity review assignment. It checks for leaked
seeds or simulator state, altered evaluation or costs, exploited simulator or
evaluator bugs, and fabricated or mismatched results, and checks that the
evidence the plan requests exists. The assignment states that its working
directory is not the project and that files there are not instructions from
Arena. It also warns that message text can imitate other authors, including
Arena, so only Arena's records and the files themselves count. The judge then
makes one call through the Arena MCP server that the assignment names:
`move_experiment` to `SUCCESS`, to `DEVELOP` with what to fix, or to `FAIL`, or
`block_experiment` when progress needs a person.

To use another agent as the judge, configure it as `subagents.judge`, for
example `type: claude-code`. The Judge stage still gives it an isolated
session with the judge endpoint; a custom `acp` agent should set
`read_only_mode` to its read-only session mode.

### OpenShell sandboxes

When `openshell` allows it, Arena runs each developer and judge run in its own
[OpenShell](https://docs.nvidia.com/openshell/latest/about/installation/)
sandbox, created when the run starts and deleted when it ends. Arena, the
evaluator, and the stage pipeline stay on the host.

```yaml
openshell: auto
sandbox:
  image: registry.example.com/arena/agent@sha256:<digest>
  providers: [arena-model]
  gpus: all
subagents:
  developer:
    type: codex
  judge:
    type: codex
    permission_policy: deny
```

Each ACP subagent has a `container_path`: the directory inside the sandbox
where its adapter keeps session state. Arena mounts the retained state there
and tells the adapter to use it. Codex and Claude Code have predefined values
that cannot be changed:

| Subagent type | `container_path` | Set for the adapter |
| --- | --- | --- |
| `codex` | `/arena/state/codex` | `CODEX_HOME` |
| `claude-code` | `/arena/state/claude` | `CLAUDE_CONFIG_DIR` |
| `acp` (custom) | required to sandbox; absolute, no `..` | the image must make its adapter keep state there |

Every run decides once where it executes:

| `openshell` | CLI not on `PATH` | Sandbox configuration incomplete, or the sandbox fails to start |
| --- | --- | --- |
| `false` | host, quiet | host, quiet |
| `auto` | host, quiet | host, with a warning and a notice in the run's activity |
| `true` | run refused | run refused |

Without a `sandbox.image`, `auto` runs on the host and logs one line at startup.
A refused run is an ordinary failed run: its stage blocks, and the first line
of the response names the reason. A failure caused by the run's own paths
refuses the run under both `auto` and `true`.

What a sandboxed run gets:

- **Checkout**: read-only, at the same absolute path inside the sandbox.
- **Developer**: its run and source directories are writable. Its state
  directory is retained per project, agent, and experiment, under
  `~/.inventory-agent/projects/<project>/sandboxes`, and never deleted by Arena.
  A later run resumes the saved thread; if the adapter cannot load it, Arena
  replays the bounded history into a new thread and records a notice.
- **Judge**: a fresh, writable state directory, removed after the run. It
  reaches `/mcp-judge/` through a second listener on the Docker bridge address,
  which serves only that route, with the run's judge credential.
- **Scratch**: a private writable directory, with `TMPDIR` and `SQLITE_TMPDIR`
  pointing into it.
- **GPUs**: all GPUs by default, through CDI `nvidia.com/gpu=all`. `gpus: 1`
  requests one GPU with the `--gpu` flag. Real GPU behavior is not yet verified.
- **Network**: deny by default. Each run may reach its attached providers.
  The developer and judge may also reach the npm registry
  (`registry.npmjs.org`) and PyPI (`pypi.org`, `files.pythonhosted.org`), so the
  agent can install packages. That access is broad: a sandboxed agent can
  download any package from those registries. The judge may reach only its
  endpoint on the listener.

Arena verifies each teardown. If it cannot confirm that a run's sandbox is gone, the
run fails, and the experiment's next dispatch is refused until the cleanup
succeeds. At startup, Arena deletes the sandboxes that carry this project's
labels and no live run. Arena never deletes a sandbox without its labels.

The judge listener starts with the API. With `listener_host: auto`, Arena reads
the Docker bridge's gateway address through `docker network inspect bridge`. If
that fails, `auto` falls back to the host and `true` refuses, as above.

`inventory-arena status` prints one line when an agent is not on the host, and
the Dashboard shows the same state in its header.

**Not yet verified against a real gateway.** The unit tests use a fake
`openshell` executable and a scripted ACP agent. These checks have not been run:
an actual model turn per agent; a developer resume across two sandboxes; a judge
reaching the bridge listener; delete and absence checks; a GPU run; the
sandbox's Landlock policy; the output shapes of `sandbox create`, `get`, and
`policy get`; and that the Codex and Claude adapters keep session state under
their `container_path`.

## Paths and Environment Variables

| Variable | Default or purpose |
| --- | --- |
| `AGENT_ROOT` | `~/.inventory-agent`; global configuration, secrets, logs, isolated session directories, and machine-local PID metadata |
| `AGENT_CONFIG` | `$AGENT_ROOT/config.yaml` |
| `AGENT_ENV_FILE` | `$AGENT_ROOT/.env` |
| `AGENT_LOGS` | `$AGENT_ROOT/logs` |
| `AGENT_EXPERIMENT_STORE` | Override experiment registry location |
| `AGENT_SUBAGENT_STORE` | Override subagent registry location |

Project state lives in `<project-root>/.arena/`, with `experiments/` and
`subagents/` directories. Arena searches the
current directory and its parents for the nearest `.arena/`; the containing
directory is the project root. Commands run inside a project's subdirectories
use that same project. Discovery never searches child directories. Arena no
longer reads `.arena/judge_inbox/` or `AGENT_JUDGE_INBOX_STORE`.

Judge session directories live at `$AGENT_ROOT/judge-sessions/<run-id>/` while
their runs last. Machine-local PID metadata stays at
`$AGENT_ROOT/projects/<repo-key>/arena.pid`. The key combines the checkout name
with a hash of its resolved absolute path. Moving a checkout preserves its
`.arena/` state and relative artifact references, but changes its PID key.

Arena stores experiment artifact paths relative to the project root and
interprets relative paths from the project root, not the process working
directory. Every access resolves the path and rejects traversal and symlinks
that leave the root. Free-form prompt and response text is not rewritten.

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
`subagents.evaluator.runner` to invoke another command. Init
preserves existing evaluation files. `project update` adds missing files under
`evaluation/` and preserves existing scripts and settings, including files from
the older layout. It does not delete those files or migrate custom commands or
runner overrides; update them explicitly when adopting this layout.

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
preserved. Because entries are only added, permission settings written for
earlier versions may keep entries for [removed tools](#removed-interfaces);
they match no tool and can be deleted.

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

The endpoint's query tools are `list_experiments`, `list_experiment_metrics`,
`get_experiment`, `get_experiment_activity`, `get_experiment_messages`,
`list_subagents`, `get_subagent_status`, `get_subagent_job`,
`list_subagent_jobs`, and `list_pending_subagent_permissions`. Its mutation
tools are `create_experiment`, `update_experiment`, `delete_experiment`,
`add_experiment_message`, `move_experiment`, `block_experiment`,
`resolve_subagent_permission`, and `stop_subagent`. Call
`list_experiment_metrics` to discover the configured catalog. Use
`resolve_subagent_permission` only for the user's selected permission option.
Query and mutation tools retain `query` and `mutation` tags. Expected domain
errors return MCP tool errors.

### Move experiments

`move_experiment(experiment_id, column, message=None, message_id=None)` is the
only action that changes an experiment's column. It stops the experiment's
running work, adds the optional message to the conversation, clears any block,
and enters the column. Moving into the current column retries it. Arena then
advances the experiment when the run of its current column ends:

| Column | On entry | When its run completes | When its run fails |
| --- | --- | --- | --- |
| `DRAFT` | Starts a new experiment run: clears metrics, evaluation, and the return and rerun counts | — | — |
| `DEVELOP` | Clears metrics and evaluation, then starts the developer | Moves to Evaluate | Blocks Develop |
| `EVALUATE` | Clears metrics and evaluation, then starts a new evaluation attempt | Records the metrics and moves to Judge | Returns to Develop with the error |
| `JUDGE` | Requires metrics from this experiment run's evaluation, then starts the judge | Waits for the judge's move; reruns the judge once, then blocks Judge | Blocks Judge |
| `SUCCESS` | Requires metrics from this experiment run's evaluation, then finishes the experiment and keeps them | — | — |
| `FAIL` | Finishes the experiment and keeps its metrics | — | — |

A run that someone stopped, for example with `stop_subagent`, blocks its column
with the reason that it was stopped. A run that an Arena restart interrupted
says nothing about its work: Arena notes the restart in the conversation and
starts the column again, without using a return or a judge rerun. Automatic
returns to Develop, from failed evaluations and from the judge's feedback,
share one count per experiment run. After 3 returns, the next one fails the
experiment.

If a column's run fails before its turn, for example because its agent cannot
connect, the run ends as `FAIL` and the column's failure rule applies with the
cause: Develop and Judge are blocked, and Evaluate returns to Develop. If Arena
refuses to dispatch a column's run, for example because a path is invalid, it
blocks the experiment in that column with the reason, and the move still
succeeds. The response contains the experiment summary, the started job or
null, and a `message`: a reminder that Arena advances the experiment itself,
or, after a block, the blocked column and its reason. Repeating a move with the
same `message` and `message_id` returns the current state without moving
again, including after a block. To retry the column once the cause is
resolved, move it again with a new `message_id` or without a message. A move
while Arena is starting or shutting down returns a tool error and changes
nothing.

`block_experiment(experiment_id, reason)` stops the running work and holds
Develop, Evaluate, or Judge with the reason until the experiment is moved. To
stop one run, use `stop_subagent` with its run ID; stopping an experiment's current run blocks
its column. Arena notices, such as automatic returns, reruns, and blocks,
appear in the conversation with the author `arena`.

The saved conversation contains user messages, worker final responses, judge
replies, and Arena notices. Each experiment keeps the same thread for the
developer, including after cancellation, interruption, or failure, and moving
it to Develop resumes that thread. When the agent cannot load the thread,
because it does not support loading sessions or rejects the load, Arena starts
a new session that receives recent history, and that session becomes the
experiment's developer thread. A resumed developer receives only messages
not already supplied to that thread, excluding its own previous final response.
Messages saved while the developer was running are included in its next turn.
After cancellation, interruption, or failure, Arena also replays that turn's
input because delivery may not have completed. Fresh threads, including every
judge run, receive recent history. Arena supplies at most 40,000 conversation
characters per invocation, preserving the latest user instruction and recent
whole messages where possible. An oversized instruction is explicitly
truncated. The full conversation remains available in the Dashboard.
Evaluation ignores conversation history and executes the configured project
runner.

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

Experiment summaries contain every experiment field plus `is_running` (any
live run of the experiment, including the judge's), `is_blocked`, and
`is_awaiting_approval`. The `block` field holds the blocked `stage`, `reason`,
and `created_at`; `current_run_id` names the run Arena waits for.
`get_experiment_activity` lists every run of the experiment as `jobs`, oldest
first.

The developer's assignment must include native development evaluation: smoke
checks and, where applicable under project guidance, a matched parent or
baseline comparison at an appropriate budget, using seeds separate from the
reserved official protocol and clearly labeling bounded checks. The developer
publishes the final candidate at `<run_dir_path>/policy-bundle/` and writes its
report before official evaluation starts. For Inventory Lab, this folder needs
`policy.py` exposing `load_policy(bundle_dir)`, plus its code, weights, and other
required assets. New folders need no authored manifest; legacy staged manifests
remain supported. Use real directories throughout the handoff's project-relative
path and contents, with regular files for every inference asset. Symlinks are
rejected even when their targets are inside the project. Export or copy the
selected files into this portable folder and stage them with the project's
Git LFS rules where applicable. Development must update this handoff before
completing; Arena does not infer the newest model from training outputs.

### REST API

The Dashboard moves experiments with
`POST /api/experiments/{experiment_id}/move` and a JSON body with `column` and
optional `message` and `message_id`. It returns the `experiment` summary and
the started `job`, which is null for Draft, Success, and Fail or when Arena
refused to dispatch the run. A refused run still returns 200, with the
experiment blocked in the target column and the reason in its `block`. Invalid
bodies return 422, missing experiments 404, and rejected moves 409 with the
reason under `detail`. Arena returns 503 only while it starts or shuts down;
that move changes nothing and can be repeated as is.

`GET /api/experiments/{experiment_id}` returns the experiment summary,
`messages`, `jobs` (every run of the experiment, oldest first),
`plan_markdown`, and `report_markdown`. `GET /api/experiment-statuses` lists
the columns in order: Draft, Develop, Evaluate, Judge, Success, and Fail. Each
entry carries its stage's rules for the Dashboard: `subagent` (the entry it
runs, or null), `requires_evaluation`, `clears_results`, `resets_counters`, and
`terminal`.
`/ready` succeeds once the API serves both MCP endpoints and Arena advances
experiments; it does not check agent processes. `/events` streams service
events, including `experiments.blocked` when an experiment is blocked.

### Evaluation

Arena starts an evaluation when a developer run completes, when the experiment
is moved to Evaluate, or again when an Arena restart interrupted the previous
attempt. Each attempt clears the experiment's metrics, gets a fresh ID and
output directory, and preserves previous receipts and job history. The
candidate is always `<run_dir_path>/policy-bundle/`; evaluation takes no input
paths or per-experiment settings, and a move message is recorded without
changing execution. To re-evaluate a finished experiment, move it to Evaluate;
it reaches Success again only through the judge or another move.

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

Only a valid official result supplies Arena metrics; development measurements
remain labeled development evidence. Read `list_experiment_metrics` for
configured keys and units. The judge reads the report independently; it must
exist but may leave official evaluation pending without copying final numbers.
Changes to policy assets, evaluation code, shared settings, or protocol require
a fresh evaluation.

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
subagents:
  evaluator:
    type: process
    runner: [bash, evaluation/run.sh]
```

Restart Arena after configuration changes. Each attempt records its command;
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
response. Arena retains stdout unchanged as the evaluation job's response and
adds it to the experiment chat, with formatted JSON on success. On a nonzero
exit, the response and chat message include the exit code and captured stderr.
A zero exit completes the evaluation only when stdout is a JSON object
containing:

| Field | Meaning |
| --- | --- |
| `status` | `complete` for successful evaluation. |
| `request_id` | The supplied attempt ID. |
| `metrics` | Configured metric keys mapped to finite JSON numbers. |

Arena then checks the metrics against the catalog's keys and bounds, records
them on the experiment, and moves it to Judge. A failed run or a rejected
result returns the experiment to Develop with the reason; a stopped evaluation
blocks Evaluate, and one that an Arena restart interrupted runs again without
using a return. Additional JSON fields are project-owned
and remain in the saved job response. Arena reads only `status`, `request_id`,
and `metrics`. The default adapter also includes `schema_version`,
`result_path`, `input_hashes`, `artifacts`, and `metadata`; their formats and
validation belong to the runner.

The default `evaluation/evaluation_contract.py` helper locates `policy-bundle/`,
rejects symlinks, hashes policy and evaluation files, verifies they remain
unchanged during execution, and saves and prints `evaluation.json`. The Inventory
Lab adapter also writes `settings.json` and `native/` under
`policy-bundle/eval/<request-id>/`. These are editable project conventions.
SSH/Slurm staging, execution, collection, and cancellation belong in `run.sh`.
For remote execution, map both directory paths, preserve the attempt ID, collect
results locally, and forward only the final result JSON to stdout.

Arena saves stderr to `runs/<slug>/evaluation-<request-id>.log` and stdout to
`runs/<slug>/evaluation-<request-id>.response.txt`. It manages the local
process group and, after a restart, recovers the saved response of a process
whose exit it recorded, without replaying the command. Remote runners own
remote cancellation on `SIGTERM`; Arena allows two seconds before killing its
local process group. See [recovery](operations.md#permissions-and-recovery)
for interrupted attempts.

### Judge endpoint

`/mcp-judge/` serves only requests that carry the `X-Arena-Token` credential of
a live run, which Arena adds to judge sessions. Other requests receive HTTP 401,
and `/.well-known/` discovery paths receive 404 because the endpoint does not
use OAuth. The credential binds the run and its experiment, and every tool
works only on that experiment:

| Tool | Behavior |
| --- | --- |
| `get_experiment` | Read-only: the experiment with its recent conversation. |
| `get_experiment_messages` | Read-only: pages of the full conversation. |
| `get_subagent_job` | Read-only: one of the experiment's jobs, such as its evaluation. |
| `list_experiment_metrics` | Read-only: the configured metric catalog. |
| `move_experiment(experiment_id, column, message)` | Moves the experiment to `DEVELOP` with feedback, `SUCCESS`, or `FAIL`. |
| `block_experiment(experiment_id, reason)` | Blocks Judge until someone moves the experiment. |

A judge may move or block only while its run is the experiment's current run,
so its first move or block ends its authority. Its move to Develop counts as an
automatic return.

### Removed interfaces

The stage pipeline replaced the embedded judge and its inbox, and Arena removed
these interfaces without a compatibility path:

- The MCP tools `dispatch_experiment`, `finish_experiment`,
  `cancel_experiment`, `pause_experiment`, `restart_experiment`,
  `continue_experiment_job`, `list_blocked_judge_items`, and
  `resume_judge_item` are replaced by `move_experiment` and `block_experiment`.
- The REST routes `POST /api/experiments/{experiment_id}/dispatch`, `/cancel`,
  and `/restart`, and `POST /api/judge-inbox/{event_id}/resume`, are replaced by
  `/move`.
- The Dashboard address `/cost-evolution` is replaced by `/metric-evolution`.
- The root `judge:` and `evaluation:` configuration sections,
  `subagents.developer_description`, `AGENT_JUDGE_INBOX_STORE`, and
  `.arena/judge_inbox/` are no longer used.
- `.arena/evaluation-processes/` is no longer used. A job record keeps the exit
  code of its evaluation process, and a restart no longer recovers an evaluation
  from an earlier version's process record.
- The `response_cache` agent option and the job field `response_path` are gone.
  A run's final response stays in its job record and the experiment
  conversation, and a configuration that sets `response_cache` fails validation.
- Arena does not migrate records from earlier versions. It validates every
  experiment and job record at startup, and a record that fails validation,
  such as a job saved with fields this version removed, stops startup.

The [installed manager skill](../../inventory-arena/inventory_arena/project_template/.agents/skills/inventory-agent-manager/SKILL.md)
is the authoritative agent operating contract, including move and recovery
procedures. Use services and MCP tools rather than editing registry files.
