# Inventory Lab Assistant Configuration

The assistant strictly validates the configuration selected by `AGENT_CONFIG`,
which defaults to `~/.inventory-lab-assistant/config.yaml`. Unknown fields and
missing required fields are errors.

```yaml
model:
  url: https://api.openai.com/v1
  name: gpt-5
  api_key_var: OPENAI_API_KEY
  max_retries: 3
  empty_response_retries: 5
  timeout: 120
agent:
  tool_call_limit:
    run: 100
    thread: 100
  model_retry:
    max_retries: 2
    on_failure: continue
    backoff_factor: 2.0
    initial_delay: 1.0
    max_delay: 60.0
    jitter: true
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
  researcher_description: AIQ-backed research agent for gathering external context and producing research reports.
  developer:
    type: codex
    model: gpt-5.4
  researcher:
    type: disabled
```

## Field Reference

- `model` (required): `url` and `name` are required. `api_key_var` is optional;
  `max_retries` defaults to `3`; `empty_response_retries` defaults to `5`;
  `timeout` defaults to `120` seconds. Empty retries end with the visible
  response `[model returned empty result]`.
- `agent` (required): `tool_call_limit.run` and `.thread` default to `100`.
  `model_retry` uses the defaults shown above and accepts `continue` or `error`.
  `summarization.model` accepts the same fields as `model`; otherwise the main
  model is used.
- `api` (optional): `host` defaults to `127.0.0.1` and `port` defaults to
  `8080`. The service hosts the Dashboard, experiment API, health and readiness
  checks, and SSE event stream.
- `logging` (optional): `max_bytes` defaults to 10 MiB per active file and
  `backup_count` defaults to `5`. Rotation uses a process-safe file lock.
- `subagents` (required): `developer` is required; `researcher` defaults to
  `type: disabled`; `max_concurrent` defaults to `4`; both descriptions are
  optional.
- A disabled researcher accepts an optional `message`. Research dispatch then
  returns that guidance without creating a job or changing experiment status.
- An `aiq` subagent requires `type: aiq` and `url`.
- A custom ACP subagent requires `type: acp` and `command`. Optional fields are
  `args: []`, `env: []`, `model: null`, `model_config_id: model`, and
  `resumable: true`.
- A `codex` or `claude-code` subagent may set only `type` and optional `model`.
  Their command, arguments, environment, model option ID, and resumability are
  fixed by the assistant.

To enable AIQ research, replace the disabled researcher with:

```yaml
researcher:
  type: aiq
  url: http://localhost:8000
```

## Paths

`AGENT_ROOT` defaults to `~/.inventory-lab-assistant`. Global configuration,
secrets, skills, and logs live there. Repository-specific state lives under
`$AGENT_ROOT/projects/<repo-key>/`, where `<repo-key>` combines the repository
directory name with the first 16 hexadecimal characters of the SHA-256 digest
of its resolved path. That directory contains `checkpoints.db`, `chat_history`,
the private `experiments/` registry, `subagents/`, and the separate
`experiment-workspaces/` tree. Each new workspace contains its mutable
`run.yaml` draft plus `runs/` and `reports/`; optional complete local scenario
bundles live under `scenarios/`. Run specifications and artifacts are never
stored inside the private registry. `AGENT_EXPERIMENT_STORE` and
`AGENT_SUBAGENT_STORE` may override the registry locations. `AGENT_CONFIG` may
select another configuration file, and `AGENT_ENV_FILE` may select another
dotenv secrets file. Application logs are written to
`$AGENT_ROOT/logs/assistant.log`; Uvicorn server, error, and access logs use
`api.log`, `api.error.log`, and `api.access.log` in the same directory.
`AGENT_LOGS` may select a different shared log directory. Assistant records
cover lifecycle transitions, stable job and experiment identifiers, recovery
decisions, and failures. Prompts, model responses, secrets, and complete
configuration payloads are not intentionally logged.

Each base log rotates to numbered backups such as `assistant.log.1` after
`logging.max_bytes`. At most `logging.backup_count` backups are retained per
base file. Small hidden lock files coordinate TUI, scheduled-run, and
multi-repository writers. Keep using `tail -F` on the stable base filename and
do not also rotate these files with `logrotate`.

## First Run and Diagnostics

`inventory-lab-assistant edit config` creates the default private `config.yaml`
when missing, then edits it safely. It opens a private `/tmp` draft with
`$EDITOR`, inserts schema or YAML failures as comment headers and reopens the
editor, then atomically replaces the active file only after validation
succeeds.

`inventory-lab-assistant edit secrets` similarly creates a private `.env` with
empty secret placeholders when missing, then edits a private `/tmp` draft with
`$EDITOR`, defaulting to `vim`. It reopens malformed dotenv files with safe
comment errors and atomically saves only valid syntax. Empty values and unknown
keys are allowed. Neither command overwrites an existing file with defaults or
writes secret values. After entering secrets yourself, run
`inventory-lab-assistant doctor`; use `--json` for automation.

`inventory-lab-assistant status` reads the configured API address and queries
an already-running `/health` and `/ready` endpoint without starting services.
It prints the Dashboard and log locations; `--json` emits structured output.
`--help`, `--version`, `edit`, `doctor`, and `status` never bootstrap the
manager, API, experiment service, or subagent service.

One assistant process owns one repository. The repository root is the nearest
Git root containing the process working directory when configuration loads.
ACP sessions use that root for repository tools and state. If a client requests
a different working directory, the requested path is added to the manager
system prompt as context without changing the process repository root.

## Experiment metric catalog

`experiments.metric_catalog.metrics` configures an ordered list of numeric
result definitions. Omitting this setting uses the five Inventory Lab defaults:

| Key | Direction | Format | Display order | Leaderboard priority |
| --- | --- | --- | --- | --- |
| `mean_total_cost` | minimize | number | 0 | 1 |
| `mean_fill_rate_percentage` | maximize | percentage | 1 | 2 |
| `mean_service_level_percentage` | maximize | percentage | 2 | 3 |
| `total_cost_std` | minimize | number | 3 | none |
| `cvar_95_total_cost` | minimize | number | 4 | none |

All defaults have minimum 0 and no unit. The percentage metrics have maximum
100; the other defaults have no maximum. An explicit `metrics: []` disables
metrics; it never restores defaults. Configuration is fixed for the service
lifetime. Bootstrap and standalone workers load the same active configuration.

For example, rank by reward, break ties by latency, and display observations:

```yaml
experiments:
  metric_catalog:
    metrics:
      - key: reward
        label: Reward
        description: Mean evaluation reward
        format: number
        direction: maximize
        display_order: 1
        leaderboard_priority: 1
      - key: latency
        label: Latency
        unit: ms
        format: number
        minimum: 0
        direction: minimize
        display_order: 0
        leaderboard_priority: 2
      - key: observations
        label: Observations
        format: number
        minimum: 0
        direction: none
        display_order: 2
```

Every definition requires `key`, `label`, `format`, `direction`, and
`display_order`. Optional fields are `description`, `unit`, `minimum`,
`maximum`, and `leaderboard_priority`. Unknown fields are rejected. Keys match
`^[a-z][a-z0-9_]*$`; labels and supplied descriptions or units cannot be blank.
Bounds must be finite numbers with minimum no greater than maximum. Display
orders are unique nonnegative integers; leaderboard priorities are unique
positive integers when supplied. Booleans and numeric strings are not valid
bounds or order values.

A nonempty catalog requires exactly one priority-1 primary metric. Priority
gaps are allowed; ranking priority and display order are independent. Direction
is `minimize`, `maximize`, or `none`; `none` cannot have a ranking priority.
Format is `number` or `percentage`. Percentages require both bounds within
[0, 100] and cannot have a unit. They represent percentage points: 98.7 means
98.7%, without scaling. Display formatting uses at most two decimal places;
numbers use locale grouping and an optional unit suffix, with no implicit
currency. Missing values display as an em dash; zero is a recorded value.

This catalog configures assistant result metadata only. It does not change
Inventory Lab simulator KPIs, evaluation protocols, or RunSpecs. Promoted results
are stored as the flat `Experiment.metrics` mapping and exposed by manager
tools, events, and experiment API responses. SUCCESS requires every configured
metric plus its verified claimed-run receipt, including when the catalog is
empty; FAIL permits partial or empty results.

The former `kpis` field and `ExperimentKPIs` model have no compatibility loader.
Existing experiment stores require separate manual handling before using this
version; changing the catalog does not migrate stored records. Keep one catalog
for the service lifetime, and do not mix profiles in an existing store. Catalog
identity and evaluation context are not recorded on each experiment.
