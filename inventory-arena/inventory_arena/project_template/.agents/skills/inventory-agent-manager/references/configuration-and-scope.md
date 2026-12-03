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
        ├── arena.pid
        └── sessions/judge/

<project-root>/.arena/
├── experiments/
└── subagents/
```

Only `config.yaml` is required before startup. `.env` supplies secrets named by
configuration. Logs and project-state directories are created as needed.

Each agent stage runs the `subagents` entry of the same name. The developer is
required and supports `codex`, `claude-code`, or custom `acp` backends.
`subagents.evaluator` runs the evaluation process described below.
`subagents.judge` accepts the same backend types as the developer. By default it
is the `codex` preset with `permission_policy: deny`. On the host, it receives
`OPENAI_API_KEY` when Arena's environment or `.env` sets it, and can otherwise
use an existing Codex login in `~/.codex`; in an OpenShell sandbox (see
`sandbox.enable` below) it receives `OPENAI_API_KEY` the same way but not host
logins. A `judge` entry replaces the whole default.

The Judge stage, not the configuration, decides how each review's session opens:

- It runs in the agent's read-only mode: `read-only` for Codex, `plan` for
  Claude Code, or a custom agent's `read_only_mode`. An agent without one runs
  in its `session_mode`.
- It is a fresh session whose working directory is
  `$AGENT_ROOT/projects/<repo-name>-<path-hash>/sessions/judge/<run-id>`,
  deleted when the run ends, and never
  resumed.
- Arena adds its `/mcp-judge/` endpoint under a name unique to the run,
  `arena_judge_<8 hex digits>`, with a credential valid only while the run
  lasts.
- Under every permission policy, Arena approves calls to that injected server
  once. `deny` declines every other permission request; when a decline ends the
  agent's turn, Arena asks it to continue with read-only access at most twice
  before the run fails. `ask` routes requests to the Dashboard, and
  `allow_once` approves each request once.

Agents receive only `PATH`, `HOME`, `SHELL`, `USER`, `TMPDIR`, `AGENT_ROOT`, and
the variables named in their `env` setting. The `sandbox.enable` option
(`auto`, the default, `true`, or `false`) runs the developer and judge in
OpenShell sandboxes when the `openshell` CLI is installed; there the project is
read-only except `src/`, `configs/`, `runs/`, `pyproject.toml`, `uv.lock`, and
`.venv` for the developer, and
credentials come from the variables named in `env`, OpenShell providers
(`sandbox.providers`), or a login inside the sandbox (`inventory-arena sandbox
login`, run by the user while Arena runs). A sandbox reaches only npm, PyPI,
and its agent's model service; `sandbox.hosts` adds endpoints for every
sandbox and a subagent's `model_hosts` for its own, so ask the user to add one
when a sandboxed agent needs another host. A sandboxed agent runs in its
`sandbox_mode`. Evaluation always runs on the host. Refresh
installed guidance with `inventory-arena project update`.

## Evaluation Runner

`subagents.evaluator` selects one explicit execution command. Only this entry
may use the `process` type:

```yaml
subagents:
  evaluator:
    type: process
    runner: [bash, evaluation/run.sh]
```

This is the default. `project init` installs the root `evaluation/` directory;
`project update` adds missing files and preserves existing customizations.
Shared tool settings are constants in `evaluation/run.sh`, passed as CLI flags
to its adapter. No separate evaluator configuration file is required. Arena
runs it when development finishes, when the experiment is moved to
`EVALUATE`, or again when an Arena restart interrupted the previous attempt;
evaluation takes no input paths. Every worker receives the shared experiment
conversation; evaluation ignores it and executes the configured script. The
final candidate is always
`<experiment.run_dir_path>/policy-bundle`, normally `runs/<slug>/policy-bundle`.
The handoff must contain regular files and real subdirectories, with no symlink
components in its path or contents. Export or copy final assets into place;
Git attributes and Git LFS do not make Git follow a symlink's target.
Each experiment uses the same project settings and protocol, read from the
actual `evaluation/run.sh` and protocol files. Developers must run their own
native development evaluation on separate seeds before handoff. Official
evaluation runs outside the developer job and alone supplies final Arena metrics.

Arena starts the runner from the project root with two final arguments: the
absolute experiment run and source directories, in that order. Environment:

- `ARENA_RUN_DIR`: the same absolute run directory as the first argument;
- `ARENA_SRC_DIR`: the same absolute source directory as the second argument;
- `ARENA_EVALUATION_REQUEST_ID`: the unique attempt ID.

The script owns candidate validation, hashes, settings, and result paths. The
backend does not inspect its inputs. The default adapter hashes the evaluation
and policy folders, excluding prior `eval/` outputs and caches, and rejects
linked handoffs. Do not change inputs while evaluation is running.

Write progress and diagnostics to stderr. Print one JSON object to stdout as
the final message, with `status: complete`, the supplied `request_id`, and finite
numeric `metrics`. Optional fields include `schema_version: 1`, `result_path`,
`input_hashes`, `artifacts`, and `metadata`. Arena saves stdout as the job's final
response and checks its attempt and metrics before recording them and moving
the experiment to Judge.

Customize the launcher for another tool, SSH, file transfers, or Slurm. Map both
paths to the remote project, preserve the attempt ID, and collect output before
returning zero. Forward only the final result JSON to stdout. The installed
`evaluation_contract.py` provides input hashing, validation, and result
publication for the default adapter; custom runners own their equivalent checks.

The Lab adapter retains `native/` and `settings.json` beside each receipt.
Effective scenario, horizon, device, environment count,
policy seed, protocol path, and protocol SHA-256 appear in `metadata.settings`
and `settings.json`; receipt input hashes identify the policy and evaluation
files. Repeated attempts retain previous results. A valid receipt and a matching
successful job are both required before Arena records the metrics.

Arena captures stderr at `<run-dir>/evaluation-<request-id>.log`, saves stdout
at `<run-dir>/evaluation-<request-id>.response.txt`, and manages the local process
group. The runner owns remote cancellation and cleanup
on `SIGTERM`, with two seconds before Arena forcibly kills the local group.
Remote cancellation must fit within that grace period. Interrupted remote work
is neither reconnected nor replayed; after a restart, Arena starts a new
attempt with a new request ID.

`project init` always installs the Inventory Lab adapter and dependencies. To use
another tool, edit the installed `evaluation/` scripts and configure the project's
metric catalog afterward. Preserve the launch and JSON response contract;
candidate layouts are project-owned. Init and update preserve edited launchers,
so adapt existing custom scripts to receive both directories explicitly.
Legacy policy manifests remain supported, but evaluation does not accept input
paths.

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
- `.arena/subagents/`: subagent registry.
- Repository `AGENTS.md`: instructions consumed by the selected external manager.
- Repository `.agents/skills/`: workflows consumed by supported external agents.
- Repository `evaluation/run.sh`: customizable evaluation execution.

Do not edit registry files directly. Use Arena MCP tools, the Dashboard, or
supported CLI commands.

Artifact paths are stored project-relative. Every access rejects traversal and
symlinks that escape the root. Resolve relative paths from the project root
even when the current directory is nested. Arena validates every registry
record at startup, and a record that fails validation stops startup. External
worker sessions are not made portable by copying state.

## Path Overrides

| Variable | Meaning |
| --- | --- |
| `AGENT_ROOT` | Shared Inventory Agent root. |
| `AGENT_CONFIG` | Configuration YAML. |
| `AGENT_ENV_FILE` | Dotenv secrets file. |
| `AGENT_LOGS` | Shared log directory. |
| `AGENT_EXPERIMENT_STORE` | Experiment registry directory. |
| `AGENT_SUBAGENT_STORE` | Subagent registry directory. |

Inside Inventory Agent, exported path variables identify the active paths.
Outside a running process they may be unset, in which case use the documented
defaults or explicit operator overrides.

Never populate secret values. It is acceptable to add comments or an empty
entry such as `OPENAI_API_KEY=` and ask the user to enter the value.
