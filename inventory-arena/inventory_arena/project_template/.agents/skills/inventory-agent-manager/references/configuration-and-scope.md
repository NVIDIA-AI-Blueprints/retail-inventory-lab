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
uses `dispatch_experiment(experiment_id=..., subagent="evaluator")`; do not pass
input paths or `thread_id`. An optional `message` adds to the shared experiment
conversation. Every worker receives its history; evaluation ignores it and
executes the configured script. The final candidate is always
`<experiment.run_dir_path>/policy-bundle`, normally `runs/<slug>/policy-bundle`.
The handoff must contain regular files and real subdirectories, with no symlink
components in its path or contents. Export or copy final assets into place;
Git attributes and Git LFS do not make Git follow a symlink's target.
Each experiment uses the same project settings and protocol, read from the
actual `evaluation/run.sh` and protocol files. Developers must run their own
native development evaluation on separate seeds before handoff. Official
evaluation runs outside the developer job and alone supplies final Arena metrics.

Arena starts the runner from the project root with one final argument: the
absolute experiment run directory. It supplies these internal environment values:

- `ARENA_EVALUATION_REQUEST_ID`: the unique attempt ID;
- `ARENA_EVALUATION_INPUT_DIGEST`: SHA-256 of the sorted, compact JSON mapping
  from logical project-relative input file paths to their SHA-256 hashes;
- `ARENA_EVALUATION_OUTPUT_DIR`: the absolute local attempt output directory,
  `<run-dir>/policy-bundle/eval/<request-id>`.

There is no external request JSON file. Arena persists its typed specification
internally. It hashes the entire evaluation directory and fixed policy folder,
excluding prior top-level `policy-bundle/eval/` outputs, cache directories, and
Python bytecode. Linked handoffs and linked candidate assets are rejected,
including project-contained links. Historical receipts remain accessible
through their persisted canonical paths. Do not change candidate or evaluator
files while an evaluation is queued or running.
Configuration changes apply to new dispatches after restarting Arena.

Customize the script for another tool, SSH, file transfers, or Slurm. Preserve
the one-argument interface and internal environment when mapping paths to another
machine. The runner must evaluate frozen files, independently compute their
actual hashes, and collect `evaluation.json` and all referenced artifacts locally
before returning zero. The generic receipt contains `schema_version: 1`,
`status: complete`, `request_id`, `input_hashes`, finite numeric `metrics`, and
output-relative `artifacts`; `metadata` carries tool-specific JSON provenance.
The installed `evaluation/evaluation_contract.py` provides `load_run`,
`verify_inputs`, and `publish_result` without importing Arena or Inventory Lab.
It handles files, hashes, and receipts; keep SSH/Slurm staging, execution,
result collection, and cancellation in `run.sh`.

The Lab adapter retains `native/` and `settings.json` beside each receipt.
Effective scenario, horizon, device, environment count,
policy seed, protocol path, and protocol SHA-256 appear in `metadata.settings`
and `settings.json`; receipt input hashes identify the policy and evaluation
files. Repeated attempts retain previous results. A valid receipt and a matching
successful job are both required for finalization.

Arena captures stdout/stderr at `<run-dir>/evaluation-<request-id>.log` and
manages the local process group. The runner owns remote cancellation and cleanup
on `SIGTERM`, with two seconds before Arena forcibly kills the local group.
Remote cancellation must fit within that grace period. Interrupted remote work
is not reconnected or replayed automatically.

`project init` always installs the Inventory Lab adapter and dependencies. To use
another tool, edit the installed `evaluation/` scripts and configure the project's
metric catalog afterward. Preserve the fixed handoff and result contract.
Existing project-owned scripts are preserved by init and update, including older
layouts. Adapt older two-argument launchers to the single run-directory argument
and internal environment explicitly; these commands do not migrate existing
custom scripts. Legacy policy manifests remain supported, but public dispatch
no longer accepts input paths.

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
