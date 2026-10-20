# Inventory Agent Configuration

Inventory Agent strictly validates the configuration selected by `AGENT_CONFIG`,
which defaults to `~/.inventory-agent/config.yaml`. Unknown fields and
missing required fields are errors.

See [Custom model endpoints](custom-model-endpoints.md) for endpoint
requirements, authentication, examples, and end-to-end validation.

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
      - key: reward
        label: Mean reward
        format: number
        direction: maximize
        display_order: 0
        leaderboard_priority: 1
      - key: latency_ms
        label: Evaluation latency
        unit: ms
        format: number
        minimum: 0
        direction: minimize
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
  developer_description: ACP-compatible coding agent for implementation, debugging, tests, and repository changes.
  developer:
    type: codex
```

## Field Reference

- `judge` (required): configures the internal experiment judge.
  `judge.model.url` and `judge.model.name` are required. `api_key_var` is optional;
  `temperature` accepts values from `0` through `2` and defaults to `0`;
  `max_retries` defaults to `3`; `timeout` defaults to `120` seconds.
  `judge.tool_call_limit` defaults to `100`, and `judge.max_concurrent` defaults
  to `4`.
- `experiments` (optional): configures the metric catalog used to validate,
  persist, rank, and display experiment results. `metric_catalog.metrics` is an
  ordered list of definitions. Omitting `experiments` uses the five Inventory
  Lab metrics; set `metrics: []` to disable result metrics.
- Each metric requires a lowercase underscore-separated `key`, human-readable
  `label`, `format` (`number` or `percentage`), `direction` (`minimize`,
  `maximize`, or `none`), and unique nonnegative `display_order`. Optional
  fields are `description`, `unit`, `minimum`, `maximum`, and a unique positive
  `leaderboard_priority`. A nonempty catalog requires exactly one priority `1`
  metric. Percentage metrics require bounds within `0` through `100`, cannot
  specify a unit, and store percentage points rather than fractions.
- `api` (optional): `host` defaults to `127.0.0.1` and `port` defaults to
  `57341`. The service hosts the Dashboard, experiment API, health and readiness
  checks, SSE event stream, and manager-facing FastMCP tools at `/mcp`.
  Existing configurations retain their explicit port. To switch them to the
  new default, update `api.port` with `inventory-arena edit config` and update
  the Arena URL in your coding agent's MCP configuration.
  Binding a non-loopback host such as `0.0.0.0` also exposes unauthenticated
  mutation tools, so restrict access at the network boundary.
- `logging` (optional): `max_bytes` defaults to 10 MiB per active file and
  `backup_count` defaults to `5`. Rotation uses a process-safe file lock.
- `subagents` (required): `developer` is required and supports `codex`,
  `claude-code`, or custom `acp` backends. `max_concurrent` defaults to `4`;
  `developer_description` is optional.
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

When upgrading from a configuration with research enabled or disabled, remove
`subagents.researcher` and `subagents.researcher_description`. The research
stage and AI-Q backend are no longer supported; these obsolete fields fail
strict configuration validation. Run `inventory-arena project update` in
existing projects to refresh the bundled workflow guidance.

Persisted research state is not automatically migrated. Projects with saved
`RESEARCH` experiments, researcher jobs, or pending research judge items need a
separate state migration before using this version. Existing report files,
secrets, and external deployments are not deleted by the upgrade.

## Paths

`AGENT_ROOT` defaults to `~/.inventory-agent`. Global configuration, secrets,
and logs live there. Repository-specific state lives in `<repo-root>/.arena/`,
containing `judge_inbox/`, `experiments/`, and `subagents/`. The nearest Git root
determines the project even when Arena starts from a nested directory.
PID metadata stays at `$AGENT_ROOT/projects/<repo-key>/arena.pid`; the key still
combines the checkout name and a hash of its resolved absolute path.
`AGENT_EXPERIMENT_STORE`, `AGENT_JUDGE_INBOX_STORE`, and
`AGENT_SUBAGENT_STORE` may override the registry locations; relative overrides
are resolved from the project root. These operator overrides also allow tests
to isolate stores without writing into the checkout. `AGENT_CONFIG` may
select another configuration file, and `AGENT_ENV_FILE` may select another
dotenv secrets file. Application logs are written to
`$AGENT_ROOT/logs/arena.log`; Uvicorn server, error, and access logs use
`api.log`, `api.error.log`, and `api.access.log` in the same directory.
`AGENT_LOGS` may select a different shared log directory. Application records
cover lifecycle transitions, stable job and experiment identifiers, recovery
decisions, and failures. Prompts, model responses, secrets, and complete
configuration payloads are not intentionally logged.

Run `inventory-arena project clear` from a repository to delete its entire
`.arena/` directory after confirmation. This removes experiments, subagent
jobs, and judge inbox state. It preserves other repository files, user-scoped
configuration, secrets, logs, and PID metadata. Stop Inventory Agent processes for that
project before clearing it.

Registries store one JSON file per record in the existing `experiments/`,
`subagents/`, and `judge_inbox/` directories. Records load into memory at startup;
saves atomically replace the corresponding file before updating memory. Use one
writer process per project, and stop Arena before editing these files externally.
Restart to load external changes. Existing DiskCache databases are not read or
migrated.
Use `--yes` only for deliberate noninteractive cleanup.

Experiment artifact paths and cached response paths are stored and exposed
relative to the project root. Absolute inputs inside that root are normalized;
relative inputs are interpreted from the root, never the process working
directory. Traversal and symlinks resolving outside the root raise errors.
This applies to configured response-cache directories as well. Paths embedded
in free-form prompts or responses are historical text and are not rewritten.

At startup, Arena validates and migrates legacy JSON registries from the
current checkout's `$AGENT_ROOT/projects/<repo-key>/` into `.arena/`, converting
artifact paths to relative paths and preserving IDs and pending work. Stop the
old daemon first. Invalid records, external paths, and conflicting destination
histories stop startup without deleting the legacy state. Successful imports
remove the old registry directories and leave the PID file in place. Explicit
store overrides are not migrated. Start the upgraded Arena before relocating
an older checkout so its path-keyed legacy state can be found.

`.arena/` is intentionally Git-trackable; commit its JSON records when preserving
project history. It contains worker prompts, responses, and pending orchestration
state. Branch switches retain the checkout's state unless Git changes those
tracked files; each worktree has its own `.arena/`. Stop Arena before checking out
different state, and use one writer per checkout. Starting a copied checkout can
resume pending judge work; external worker sessions remain backend-specific.
The Slurm sync script excludes `.arena/`.

## MCP Tool Access

The Streamable HTTP endpoint at `http://127.0.0.1:57341/mcp` exposes
experiment, metric-catalog, subagent, and blocked-judge-recovery operations.
External managers consume this endpoint through their
repository-installed MCP configuration. Arena must already be running before a
manager calls its tools.
Pending ACP permissions can be inspected with
`list_pending_subagent_permissions`; after the user chooses one of the returned
options, submit its exact option ID with `resolve_subagent_permission`.
Wildcard bind hosts resolve to `127.0.0.1` for this local client connection.
Call `list_experiment_metrics` before finalization instead of assuming a fixed
set of result fields. Manager recovery is limited to listing blocked judge
items and resuming one after its cause is resolved. The endpoint does not
expose manager prompt text, resources, sampling, or registries. Query and
mutation tools retain `query` and `mutation` tags, and expected domain errors
preserve their JSON-string results.

Start the core services, judge automation, Dashboard, and MCP endpoint:

```bash
inventory-arena run
```

Run the same Arena in the background from the current project:

```bash
inventory-arena start
inventory-arena status
inventory-arena logs
inventory-arena logs -f
inventory-arena restart
inventory-arena stop
```

The project state records the daemon PID and its launch directory. Application
logs use the configured log directory's `arena.log`; `inventory-arena logs`
reads that target. `inventory-arena status` checks API health and readiness,
not just the recorded process PID.

A typical MCP client entry is:

```json
{
  "mcpServers": {
    "inventory-agent": {
      "url": "http://127.0.0.1:57341/mcp"
    }
  }
}
```

Inspect the server and make a safe query with the installed FastMCP client:

```python
import asyncio

from fastmcp import Client


async def inspect() -> None:
    async with Client("http://127.0.0.1:57341/mcp") as client:
        tools = await client.list_tools()
        print([tool.name for tool in tools])
        print((await client.call_tool("list_experiments", {})).data)


asyncio.run(inspect())
```

MCP callers do not provide workspace or manager-thread routing metadata. The
server manages one project root, and experiments retain their own durable links
to subagent jobs.

Each base log rotates to numbered backups such as `arena.log.1` after
`logging.max_bytes`. At most `logging.backup_count` backups are retained per
base file. Small hidden lock files coordinate concurrent writers. Keep using
`tail -F` on the stable base filename and
do not also rotate these files with `logrotate`.

## First Run and Diagnostics

`inventory-arena edit config` creates the default private `config.yaml`
when missing, then edits it safely. It opens a private `/tmp` draft with
`$EDITOR`, inserts schema or YAML failures as comment headers and reopens the
editor, then atomically replaces the active file only after validation
succeeds.

`inventory-arena edit secrets` similarly creates a private `.env` with
empty secret placeholders when missing, then edits a private `/tmp` draft with
`$EDITOR`, defaulting to `vim`. It reopens malformed dotenv files with safe
comment errors and atomically saves only valid syntax. Empty values and unknown
keys are allowed. Neither command overwrites an existing file with defaults or
writes secret values. After entering secrets yourself, start Arena with
`inventory-arena run` to see startup errors in the terminal.

`inventory-arena status` reads the configured API address and queries
an already-running `/health` and `/ready` endpoint without starting services.
It prints the Dashboard and log locations; `--json` emits structured output.
`--help`, `--version`, `edit`, and `status` never bootstrap application services.

One Inventory Agent process owns one repository. The repository root is the
nearest Git root containing the process working directory when configuration
loads. External managers connect to that repository's Arena MCP endpoint.
