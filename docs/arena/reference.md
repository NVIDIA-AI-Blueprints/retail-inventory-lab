# Arena Reference

## CLI Commands

| Command | Purpose |
| --- | --- |
| `inventory-arena run` | Start services, judge automation, Dashboard, and MCP in the foreground. |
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
judge:
  model:
    url: https://openrouter.ai/api/v1
    name: nvidia/nemotron-3-super-120b-a12b:free
    api_key_var: OPENROUTER_API_KEY
    temperature: 0
    max_retries: 3
    timeout: 120
  tool_call_limit: 100
  max_concurrent: 4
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
```

### Configuration fields

- `judge` (required): configures the internal experiment judge.
  `judge.model.url` and `judge.model.name` are required. `api_key_var` is optional;
  `temperature` accepts values from `0` through `2` and defaults to `0`;
  `max_retries` defaults to `3`; `timeout` defaults to `120` seconds.
  `judge.tool_call_limit` defaults to `100`, and `judge.max_concurrent` defaults
  to `4`.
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
  checks, SSE event stream, and manager-facing FastMCP tools at `/mcp`.
  Keep the configured port and your manager's MCP URL aligned.
  Binding a non-loopback host such as `0.0.0.0` also exposes unauthenticated
  mutation tools, so restrict access at the network boundary.
- `logging` (optional): `max_bytes` defaults to 10 MiB per active file and
  `backup_count` defaults to `5`. Rotation uses a process-safe file lock.
- `subagents` (required): `developer` is required and supports `codex`,
  `claude-code`, or custom `acp` backends. `max_concurrent` defaults to `4`;
  `developer_description` is optional. The explicit evaluation stage uses
  Arena's built-in process backend, separately configured by `evaluation`.
- A custom ACP subagent requires `type: acp` and `command`. Optional fields are
  `args: []`, `env: []`, `model: null`, `model_config_id: model`, `session_mode: null`, and
  `resumable: true`. `permission_policy` defaults to `allow_once`; set it to
  `ask` to route requests to the Dashboard or `deny` to reject every request.
- A `codex` or `claude-code` subagent may set `type`, optional `model`, and
  optional `permission_policy`. Their command, arguments, environment, model
  option ID, `auto` session mode, and resumability are fixed by Inventory Agent.
  Both presets default to `ask`: a running tool request pauses until the user
  selects one of the ACP adapter's choices in the Dashboard subagent-job dialog.
  The job reports `WAITING` while that choice is pending, then returns to
  `RUNNING` after the permission is resolved.

The executable schema and defaults live in
[`inventory-arena/inventory_arena/config.py`](../../inventory-arena/inventory_arena/config.py).

## Custom Model Endpoints

Inventory Agent can use any endpoint that implements the OpenAI-compatible
chat-completions API. The model must support streaming responses and tool
calling well enough to operate the internal judge.

Open the active configuration with:

```bash
inventory-arena edit config
```

Configure the judge model:

```yaml
judge:
  model:
    url: https://models.example.com/v1
    name: provider/model-name
    api_key_var: CUSTOM_MODEL_API_KEY
    temperature: 0
    max_retries: 3
    timeout: 120
```

- `url` is the API base URL, usually ending in `/v1`. Do not include
  `/chat/completions`; Inventory Agent adds the operation path.
- `name` is the exact model identifier accepted by the provider.
- `api_key_var` names the environment variable containing the credential. It
  is not the credential itself.
- `temperature` controls sampling randomness from `0` through `2` and defaults
  to the lowest sampling randomness at `0`.
- `max_retries` controls request retries, and `timeout` is measured in seconds.

### Authentication

Edit the Inventory Agent secret file:

```bash
inventory-arena edit secrets
```

Add the variable named by `api_key_var` and enter its value in the editor:

```dotenv
CUSTOM_MODEL_API_KEY=
```

Never place the secret value in `config.yaml`, a VS Code setting, a command
argument, or chat. For a local endpoint that does not require authentication,
omit `api_key_var` or set it to `null`:

```yaml
judge:
  model:
    url: http://localhost:11434/v1
    name: local-model
    api_key_var: null
```

### Endpoint validation

Run:

```bash
inventory-arena run
```

The configuration editor validates YAML and the supported schema. Successful
startup does not prove that the remote endpoint, model identifier, credentials,
tool calling, or streaming behavior works. A completed experiment job that
reaches the judge provides the end-to-end model check.

If a request fails, verify the base URL, model identifier, secret-variable name,
provider account access, and endpoint support for OpenAI-compatible tool calls.
Inventory Agent does not currently expose configuration for arbitrary custom
HTTP headers or provider-specific request fields.

### Model scope

`judge.model` configures only the internal judge. It does not configure
an external manager or an ACP coding subagent. Configure those runtimes through their own
supported model settings.

## Paths and Environment Variables

| Variable | Default or purpose |
| --- | --- |
| `AGENT_ROOT` | `~/.inventory-agent`; global configuration, secrets, logs, and machine-local PID metadata |
| `AGENT_CONFIG` | `$AGENT_ROOT/config.yaml` |
| `AGENT_ENV_FILE` | `$AGENT_ROOT/.env` |
| `AGENT_LOGS` | `$AGENT_ROOT/logs` |
| `AGENT_EXPERIMENT_STORE` | Override experiment registry location |
| `AGENT_JUDGE_INBOX_STORE` | Override judge inbox registry location |
| `AGENT_SUBAGENT_STORE` | Override subagent registry location |

Project state lives in `<project-root>/.arena/`, with `experiments/`, `subagents/`,
and `judge_inbox/` directories. Arena searches the current directory and its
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
subagent activity and permissions, and blocked-judge recovery. Call
`list_experiment_metrics` to discover the configured catalog. Use
`list_pending_subagent_permissions` and `resolve_subagent_permission` for the
user's selected permission option. Query and mutation tools retain `query`
and `mutation` tags. Expected domain errors return MCP tool errors.

### Dispatch experiment work

`dispatch_experiment` selects the worker role for a linked experiment job:

| Argument | Meaning |
| --- | --- |
| `experiment_id` | Existing experiment identifier. |
| `subagent` | Required role: `developer` or `evaluator`. |
| `message` | Optional message to append to the experiment conversation before dispatch. |
| `thread_id` | Optional existing developer thread; must match the experiment's saved thread once assigned. Resumable workers reuse it automatically. Omit for `evaluator`. |

The saved conversation contains user messages, worker final responses, and
judge replies. Each experiment keeps the same thread for a resumable worker,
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

The developer role advances the experiment to `DEVELOP`. Its assignment must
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
completing; Arena does not infer the newest model from training outputs.

The Dashboard uses `POST /api/experiments/{experiment_id}/dispatch` with the
same role arguments in its JSON body, omitting `experiment_id` from the body.
Successful requests return an `experiment`, `job`, and `message`. Invalid body
shapes return HTTP 422; missing experiments return 404, lifecycle conflicts
return 409, and unavailable worker backends return 503. Dispatch errors include
corrective details under `detail`.

Board moves to Draft call `POST /api/experiments/{experiment_id}/restart`,
which stops linked work and clears the current evaluation and metrics while
preserving files and job history. Moving to Fail calls the corresponding
`/cancel` endpoint. Moving to the current column does nothing, and Success has
no manual drop action.

### Explicit evaluation

After development finishes, call `dispatch_experiment` with the
`experiment_id` and `subagent="evaluator"`. This advances the experiment to
`EVALUATE` and launches the official runner outside the developer job. Input
paths and `thread_id` are not evaluator arguments; an optional `message` is
recorded in the conversation without changing execution. The candidate is
always `<run_dir_path>/policy-bundle/`.

To re-evaluate a completed candidate, dispatch the evaluator directly from
`SUCCESS` or `FAIL`. Each attempt clears displayed metrics, gets a fresh ID and
output directory, and preserves previous receipts and job history. No developer
job or restart is required. Active experiment work must finish first; `DRAFT`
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

`finish_experiment` requires a valid receipt and a matching runner job in `DONE`,
then validates final metrics against the receipt. A receipt left by a failed
runner is insufficient. Only the official receipt supplies final Arena metrics;
development measurements remain labeled development evidence. Read
`list_experiment_metrics` for configured keys and units. The judge reads the
report independently; it must exist but may leave official evaluation pending
without copying final numbers. Changes to policy assets, evaluation code,
shared settings, or protocol require a fresh evaluation. Dispatch accepts no
per-experiment scenario, horizon, runtime, or protocol overrides.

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
captured stderr. Finalizing an experiment additionally requires a successful
job and a JSON response containing:

| Field | Meaning |
| --- | --- |
| `status` | `complete` for successful evaluation. |
| `request_id` | The supplied attempt ID. |
| `metrics` | Configured metric keys mapped to finite JSON numbers. |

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
