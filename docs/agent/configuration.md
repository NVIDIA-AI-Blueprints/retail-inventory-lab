# Inventory Agent Configuration

The assistant strictly validates the configuration selected by `AGENT_CONFIG`,
which defaults to `~/.inventory-agent/config.yaml`. Unknown fields and
missing required fields are errors.

See [Custom model endpoints](custom-model-endpoints.md) for endpoint
requirements, authentication, examples, and end-to-end validation.

```yaml
model:
  url: https://openrouter.ai/api/v1
  name: nvidia/nemotron-3-ultra-550b-a55b:free
  api_key_var: OPENROUTER_API_KEY
  temperature: 0
  max_retries: 3
  empty_response_retries: 5
  timeout: 120
judge_model: null
agent:
  tool_call_limit: 100
  judge_max_concurrent: 4
  sandbox:
    read_only_mounts: []
    read_write_mounts: []
  summarization:
    model: null
    trigger_tokens: 750000
    keep_messages: 15
api:
  host: 127.0.0.1
  port: 8080
logging:
  max_bytes: 10485760
  backup_count: 5
subagents:
  max_concurrent: 4
  developer_description: ACP-compatible coding agent for implementation, debugging, tests, and repository changes.
  researcher_description: Research agent for gathering external context and producing research reports.
  developer:
    type: codex
  researcher:
    type: disabled
```

## Field Reference

- `model` (required): `url` and `name` are required. `api_key_var` is optional;
  `temperature` accepts values from `0` through `2` and defaults to `0`;
  `max_retries` defaults to `3`; `empty_response_retries` defaults to `5`;
  `timeout` defaults to `120` seconds. Empty retries end with the visible
  response `[model returned empty result]`.
- `judge_model` (optional): accepts the same fields as `model`. When omitted or
  `null`, the judge uses the main model configuration.
- `agent` (required): `tool_call_limit` limits each manager run and defaults to `100`.
  `judge_max_concurrent` limits judge model runs across experiments and defaults
  to `4`.
  `sandbox.read_only_mounts` and `sandbox.read_write_mounts` accept lists of
  additional existing host directories mounted at identical absolute paths.
  A leading `~` is expanded before validation. Missing paths and non-directory
  paths are configuration errors. Read-only mounts support inspection;
  read/write mounts also permit file changes and shell writes.
  `summarization.model` accepts the same fields as `model`; otherwise the main
  model is used.
- `api` (optional): `host` defaults to `127.0.0.1` and `port` defaults to
  `8080`. The service hosts the Dashboard, experiment API, health and readiness
  checks, SSE event stream, and manager-facing FastMCP tools at `/mcp`.
  Binding a non-loopback host such as `0.0.0.0` also exposes unauthenticated
  mutation tools, so restrict access at the network boundary.
- `logging` (optional): `max_bytes` defaults to 10 MiB per active file and
  `backup_count` defaults to `5`. Rotation uses a process-safe file lock.
- `subagents` (required): `developer` is required; `researcher` defaults to
  `type: disabled`; `max_concurrent` defaults to `4`; both descriptions are
  optional.
- A disabled researcher accepts an optional `message`. Research dispatch then
  returns that guidance without creating a job or changing experiment status.
- An `aiq` subagent requires `type: aiq` and `url`.
- A custom ACP subagent requires `type: acp` and `command`. Optional fields are
  `args: []`, `env: []`, `model: null`, `model_config_id: model`, `session_mode: null`, and
  `resumable: true`. `permission_policy` defaults to `allow_once`; set it to
  `ask` to route requests to the Dashboard or `deny` to reject every request.
- A `codex` or `claude-code` subagent may set `type`, optional `model`, and
  optional `permission_policy`. Their command, arguments, environment, model
  option ID, `auto` session mode, and resumability are fixed by the assistant.
  Both presets default to `ask`: a running tool request pauses until the user
  selects one of the ACP adapter's choices in the Dashboard subagent-job dialog.
  The job reports `WAITING` while that choice is pending, then returns to
  `RUNNING` after the permission is resolved.

To enable [AIQ](https://build.nvidia.com/nvidia/aiq) research, replace the
disabled researcher with:

```yaml
researcher:
  type: aiq
  url: http://localhost:8000
```

## Paths

`AGENT_ROOT` defaults to `~/.inventory-agent`. Global configuration,
secrets, skills, and logs live there. Repository-specific state lives under
`$AGENT_ROOT/projects/<repo-key>/`, where `<repo-key>` combines the repository
directory name with the first 16 hexadecimal characters of the SHA-256 digest
of its resolved path. That directory contains `checkpoints.db`,
`judge_checkpoints.db`, `judge_inbox/`, `chat_history`, `experiments/`, and
`subagents/`. `AGENT_EXPERIMENT_STORE`, `AGENT_JUDGE_INBOX_STORE`, and
`AGENT_SUBAGENT_STORE` may override the registry locations. `AGENT_CONFIG` may
select another configuration file, and `AGENT_ENV_FILE` may select another
dotenv secrets file. Application logs are written to
`$AGENT_ROOT/logs/assistant.log`; Uvicorn server, error, and access logs use
`api.log`, `api.error.log`, and `api.access.log` in the same directory.
`AGENT_LOGS` may select a different shared log directory. Assistant records
cover lifecycle transitions, stable job and experiment identifiers, recovery
decisions, and failures. Prompts, model responses, secrets, and complete
configuration payloads are not intentionally logged.

Run `inventory-agent project clear` from a repository to delete its entire
project-state directory after confirmation. This removes manager and judge
sessions, terminal history, experiments, subagent jobs, and judge inbox state.
It preserves repository files and user-scoped configuration, memory, skills,
and logs. Stop Inventory Agent processes for that project before clearing it.
Use `--yes` only for deliberate noninteractive cleanup.

## MCP Tool Access

The Streamable HTTP endpoint at `http://127.0.0.1:8080/mcp` exposes 19
experiment, subagent, and blocked-judge-recovery operations used by the
manager. The manager derives this endpoint from `api.host` and `api.port`,
discovers its LangChain tools over MCP, and does not register duplicate
in-process workflow tools. Arena must already be running before `acp` or `exec`
constructs the manager.
Pending ACP permissions can be inspected with
`list_pending_subagent_permissions`; after the user chooses one of the returned
options, submit its exact option ID with `resolve_subagent_permission`.
Wildcard bind hosts resolve to `127.0.0.1` for this local client connection.
Judge-only finalization is not exposed. Manager recovery is limited to listing
blocked judge items and resuming one after its cause is resolved. The endpoint
does not expose manager prompt text, resources, sampling, or registries. Query
and mutation tools retain `query` and `mutation` tags, and expected domain
errors preserve their JSON-string results.

Start the core services, judge automation, Dashboard, and MCP endpoint without
an in-process manager agent or ACP frontend:

```bash
inventory-agent arena run
```

Run the same Arena in the background from the current project:

```bash
inventory-agent arena start
inventory-agent arena status
inventory-agent arena logs
inventory-agent arena logs -f
inventory-agent arena restart
inventory-agent arena stop
```

The project state records the daemon PID and its launch directory. Arena
application logs use the configured log directory's `arena.log`; `arena logs`
reads that existing role-specific logging target.

A typical MCP client entry is:

```json
{
  "mcpServers": {
    "inventory-agent": {
      "url": "http://127.0.0.1:8080/mcp"
    }
  }
}
```

Inspect the server and make a safe query with the installed FastMCP client:

```python
import asyncio

from fastmcp import Client


async def inspect() -> None:
    async with Client("http://127.0.0.1:8080/mcp") as client:
        tools = await client.list_tools()
        print([tool.name for tool in tools])
        print((await client.call_tool("list_experiments", {})).data)


asyncio.run(inspect())
```

MCP callers do not provide workspace or assistant-thread routing metadata. The
server manages one project root, and experiments retain their own durable links
to subagent jobs.

Each base log rotates to numbered backups such as `assistant.log.1` after
`logging.max_bytes`. At most `logging.backup_count` backups are retained per
base file. Small hidden lock files coordinate TUI, scheduled-run, and
multi-repository writers. Keep using `tail -F` on the stable base filename and
do not also rotate these files with `logrotate`.

## First Run and Diagnostics

`inventory-agent edit config` creates the default private `config.yaml`
when missing, then edits it safely. It opens a private `/tmp` draft with
`$EDITOR`, inserts schema or YAML failures as comment headers and reopens the
editor, then atomically replaces the active file only after validation
succeeds.

`inventory-agent edit secrets` similarly creates a private `.env` with
empty secret placeholders when missing, then edits a private `/tmp` draft with
`$EDITOR`, defaulting to `vim`. It reopens malformed dotenv files with safe
comment errors and atomically saves only valid syntax. Empty values and unknown
keys are allowed. Neither command overwrites an existing file with defaults or
writes secret values. After entering secrets yourself, run
`inventory-agent doctor`; use `--json` for automation.

`inventory-agent edit memory` creates the private user-profile
`~/.inventory-agent/AGENTS.md` when missing and opens it directly with
`$EDITOR`, defaulting to `vim`. DeepAgents loads this file as persistent memory
for future assistant sessions.

`inventory-agent status` reads the configured API address and queries
an already-running `/health` and `/ready` endpoint without starting services.
It prints the Dashboard and log locations; `--json` emits structured output.
`--help`, `--version`, `edit`, `doctor`, and `status` never bootstrap the
manager, API, experiment service, or subagent service.

One assistant process owns one repository. The repository root is the nearest
Git root containing the process working directory when configuration loads.
ACP sessions use that root for repository tools and state. If a client requests
a different working directory, the requested path is added to the manager
system prompt as context without changing the process repository root.
