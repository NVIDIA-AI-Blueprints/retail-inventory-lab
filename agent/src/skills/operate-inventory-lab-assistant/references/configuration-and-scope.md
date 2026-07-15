# Configuration and Scope

## Default Layout

`AGENT_ROOT` defaults to `~/.inventory-lab-assistant`:

```text
~/.inventory-lab-assistant/
├── config.yaml
├── .env
├── AGENTS.md
├── skills/
├── logs/
│   ├── assistant.log
│   ├── api.log
│   ├── api.error.log
│   ├── api.access.log
│   └── <base-log>.1 ... <base-log>.N
└── projects/
    └── <repo-name>-<path-hash>/
        ├── checkpoints.db
        ├── chat_history
        ├── experiments/
        │   └── cache.db
        └── subagents/
            └── cache.db
```

Only `config.yaml` is required before startup. Other paths are created or used
as their features need them. Hidden log lock files and numbered backups are
normal products of process-safe rotation.

## User-Scoped Files

- `config.yaml`: strictly validated model, agent, API, and subagent
  configuration. Unknown and missing required fields fail startup.
- `.env`: secrets loaded by the CLI. Configuration names secret environment
  variables; it does not embed their values.
- `AGENTS.md`: cross-project user instructions loaded into manager memory when
  present.
- `skills/`: cross-project user skills. These override bundled skills with the
  same name but are overridden by repository `.agents/skills`.
- `logs/`: shared application and API logs for processes using this
  `AGENT_ROOT`.

Use user scope only when the behavior should follow the user across projects.

The developer subagent is required. The researcher defaults to
`type: disabled`; its optional `message` tells the manager how to continue when
research is requested. Enabling research requires configuring an active
backend, such as AIQ, in the active `AGENT_CONFIG` file.

## Project-Scoped Files

The nearest Git root containing the process working directory determines the
project. The project key combines the repository directory name and a stable
hash of its resolved absolute path. Moving or cloning a repository to another
path therefore creates a different project state directory.

- Repository `AGENTS.md`: project instructions loaded into manager memory.
- Repository `.agents/skills/`: project workflows with highest skill
  precedence.
- `projects/<repo-key>/checkpoints.db`: LangGraph conversation checkpoints.
- `projects/<repo-key>/chat_history`: terminal input history for the built-in
  chat UI.
- `projects/<repo-key>/experiments/cache.db`: experiment registry owned by the
  experiment service.
- `projects/<repo-key>/subagents/cache.db`: subagent registry owned by the
  subagent service.

Do not edit database files directly. Use `session` CLI commands for checkpoint
threads and assistant tool calls for experiment and subagent records.

## Built-In Skills and Precedence

The harness loads skills in this order, with later definitions winning by name:

1. Skills bundled in the installed application.
2. `$AGENT_ROOT/skills`.
3. `<repository>/.agents/skills`.

Bundled skills are read-only product assets. Runtime improvements belong in a
writable user or project location.

## Path Overrides

### Find the active configuration

Inside a running assistant, use `AGENT_CONFIG` as the source of truth:

```bash
printf '%s\n' "$AGENT_CONFIG"
```

During configuration loading, the harness selects the environment override or
default path, expands the user home, creates its parent directory, and exports
the selected path back to `AGENT_CONFIG`. The agent shell inherits that
environment. The TUI-launched ACP child inherits it as well.

This means the agent can find its own configuration without assuming the
default location. Outside an initialized assistant process, `AGENT_CONFIG` may
still be unset; then apply the documented default or operator-provided override.

These environment variables replace defaults:

| Variable | Meaning |
| --- | --- |
| `AGENT_ROOT` | Global assistant root |
| `AGENT_CONFIG` | Configuration YAML |
| `AGENT_ENV_FILE` | dotenv secrets file |
| `AGENT_AGENTS_MD` | User-level instruction file |
| `AGENT_SKILLS` | User-level skills directory |
| `AGENT_LOGS` | Shared log directory |
| `AGENT_EXPERIMENT_STORE` | Experiment registry directory |
| `AGENT_SUBAGENT_STORE` | Subagent registry directory |

Path overrides can change the real location, so inspect the process environment
before claiming a file is at its default path. `AGENT_IGNORE_SIGINT` is an
internal TUI-child control, not a normal operator setting.

## Secret Changes

Never populate secret values. It is acceptable to add a commented explanation
or an empty entry such as `OPENAI_API_KEY=` to the configured `.env`. Then ask
the user to enter the value and provide a clickable link to the actual file.
