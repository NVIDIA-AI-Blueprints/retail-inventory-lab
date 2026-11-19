# Configuration and Scope

## Default Layout

`AGENT_ROOT` defaults to `~/.inventory-agent`:

```text
~/.inventory-agent/
├── config.yaml
├── .env
├── logs/
│   ├── arena.log
│   ├── api.log
│   ├── api.error.log
│   └── api.access.log
└── projects/
    └── <repo-name>-<path-hash>/
        └── arena.pid

<project-root>/.arena/
├── experiments/
├── judge_inbox/
└── subagents/
```

Only `config.yaml` is required before startup. `.env` supplies secrets named by
configuration. Logs and project-state directories are created as needed.

The developer subagent is required and supports `codex`, `claude-code`, or
custom `acp` backends. Remove obsolete `subagents.researcher` and
`subagents.researcher_description` entries when upgrading an older config;
strict validation rejects them. Refresh installed guidance with
`inventory-arena project update`.

## Evaluation Runner

The optional Arena configuration selects one explicit execution command:

```yaml
evaluation:
  runner: [bash, evaluation/run.sh]
```

This is the default. `project init` installs the root `evaluation/` directory;
`project update` adds missing files and preserves existing customizations.
Shared tool settings are constants in `evaluation/run.sh`, passed as CLI flags
to its adapter. No separate evaluator configuration file is required. Dispatch
uses `dispatch_experiment` with `subagent="evaluator"`, the experiment ID, and
optional named `inputs`; omit `prompt` and `thread_id` for this role. Each
experiment uses the same project settings and protocol, read from the actual
`evaluation/run.sh` and protocol files. Developers must run their own native
development evaluation on separate seeds before handoff. Official evaluation
runs outside the developer job and alone supplies final Arena metrics.
The runner starts from the project root with an absolute JSON request path and
an absolute local output directory as its two final arguments. The request
contains `schema_version: 1`, `request_id`, `evaluation_path: evaluation`, named `inputs`,
`input_hashes`, `result_path`, `log_path`, and the recorded `runner` command.
Arena hashes the entire evaluation directory and declared input files, excluding
Python `__pycache__` directories, without interpreting their tool-specific schemas.
Paths within the JSON are project-relative; only the two appended arguments are
absolute. Configuration
changes apply to new dispatches after restarting Arena; avoid changing the
script during active or queued evaluation.

Customize the script for another tool, SSH, file transfers, or Slurm. It must
evaluate the frozen inputs, independently compute their actual hashes, and
collect `evaluation.json` and referenced artifacts locally before returning
zero. The generic receipt contains `schema_version: 1`, `status: complete`,
`request_id`, `input_hashes`, finite numeric `metrics`, and output-relative
`artifacts`; `metadata` is optional. The installed
`evaluation/evaluation_contract.py` loads requests, verifies actual input files,
and publishes receipts. A receipt and a matching successful job are both
required for finalization. Arena captures stdout/stderr beside the output
directory. It manages the local process group; the runner owns remote cancellation and cleanup on
`SIGTERM`, with two seconds before Arena forcibly kills the local group.
Remote cancellation must fit within that grace period. Interrupted remote work
is not reconnected or replayed automatically.

`project init` defaults to `--evaluator inventory-lab`, which installs the Lab
adapter and dependencies. `--evaluator custom` installs neutral project guidance
and an evaluator stub, without Inventory Lab or cuOpt dependencies. Implement
the stub using the generic contract and configure the project's metric catalog.

Existing scripts and evaluator settings, including files from the older layout,
are preserved during project update. Migrate custom commands and any
`evaluation.runner` override explicitly; update does not delete or rewrite them.

## Project Scope

The nearest ancestor containing `.arena/`, including the current directory,
determines the project. State is stored there; it is Git-trackable and excluded
from Slurm synchronization. Each worktree has separate state. Only PID metadata
uses the checkout name and absolute-path hash under `AGENT_ROOT`.

`project init` creates a tracked `.arena/.gitkeep` marker for an empty project.
Project commands require a marker; they do not fall back to the current folder
or a Git root when none is found, and they do not search child directories.
Global config/secrets editing, logs, help, and version remain available outside
projects. Nested Arena projects within one Git repository are independent.

- `.arena/experiments/`: experiment registry.
- `.arena/judge_inbox/`: queued and blocked judge work.
- `.arena/subagents/`: subagent registry.
- Repository `AGENTS.md`: instructions consumed by the selected external manager.
- Repository `.agents/skills/`: workflows consumed by supported external agents.
- Repository `evaluation/run.sh`: customizable evaluation execution.

Do not edit registry files directly. Use Arena MCP tools, the Dashboard, or
supported CLI commands.

Artifact paths are project-relative. Absolute inputs inside the root are
normalized; traversal and symlinks escaping it are rejected. Resolve relative
paths from the project root even when the current directory is nested.
Old prerelease registries are not imported automatically. Arena leaves them
untouched and uses `.arena/` by default. Copied pending judge work can resume on startup;
external worker sessions are not made portable by copying state.

## Path Overrides

| Variable | Meaning |
| --- | --- |
| `AGENT_ROOT` | Shared Inventory Agent root. |
| `AGENT_CONFIG` | Configuration YAML. |
| `AGENT_ENV_FILE` | Dotenv secrets file. |
| `AGENT_LOGS` | Shared log directory. |
| `AGENT_EXPERIMENT_STORE` | Experiment registry directory. |
| `AGENT_JUDGE_INBOX_STORE` | Judge inbox registry directory. |
| `AGENT_SUBAGENT_STORE` | Subagent registry directory. |

Inside Inventory Agent, exported path variables identify the active paths.
Outside a running process they may be unset, in which case use the documented
defaults or explicit operator overrides.

Never populate secret values. It is acceptable to add comments or an empty
entry such as `OPENAI_API_KEY=` and ask the user to enter the value.
