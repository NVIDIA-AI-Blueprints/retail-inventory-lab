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

## Project Scope

The nearest Git root containing the process working directory determines the
project. State is stored in its `.arena/`, which is Git-trackable and excluded
from Slurm synchronization. Each worktree has separate state. Only PID metadata
uses the checkout name and absolute-path hash under `AGENT_ROOT`.

- `.arena/experiments/`: experiment registry.
- `.arena/judge_inbox/`: queued and blocked judge work.
- `.arena/subagents/`: subagent registry.
- Repository `AGENTS.md`: instructions consumed by the selected external manager.
- Repository `.agents/skills/`: workflows consumed by supported external agents.

Do not edit registry files directly. Use Arena MCP tools, the Dashboard, or
supported CLI commands.

Artifact paths are project-relative. Absolute inputs inside the root are
normalized; traversal and symlinks escaping it are rejected. Resolve relative
paths from the project root even when the current directory is nested.
Startup migrates legacy JSON registries for the current checkout before loading
services. Stop the old daemon first; conflicts or invalid records stop migration
without deleting legacy data. Explicit store overrides are left alone. Migrate
before moving an old checkout. Copied pending judge work can resume on startup;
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
