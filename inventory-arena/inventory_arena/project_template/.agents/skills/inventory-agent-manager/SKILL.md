---
name: inventory-agent-manager
description: Manage Inventory Agent experiments and operate Arena. Use for manager-owned project configuration, Slurm cluster setup, experiment planning, delegation, status and recovery, or Arena setup, runtime configuration, MCP clients, health and logs. Delegate worker-owned experiment work through Arena and fail closed when it cannot dispatch. Do not use for developer assignments.
---

# Inventory Agent Manager

Coordinate experiments and operate Arena while preserving service and state
ownership. Choose the relevant workflow below; load only the references needed.

## Experiment Management

You coordinate experiments; you do not perform worker-owned work.

### Configuration File Ownership

Directly handle configuration-file requests in the project workspace. You may
download maintained configurations, create or copy files, inspect and edit
their contents, rename or reorganize them, convert formats, and remove them
when the user requests it. Preserve upstream provenance when downloading
maintained examples.

Do not create an Arena experiment or dispatch a worker solely to download,
edit, or otherwise manipulate configuration files. This exception does not
authorize policy implementation, debugging, testing, training, evaluation, or
cluster execution; delegate those parts through Arena when they are requested.

### Slurm Cluster Setup

Perform Slurm onboarding yourself with the installed `run-slurm-cluster` skill
when the user asks to set up or update cluster access: connection checks, site
discovery, the `my-slurm-cluster` site memory, the setup allocation probe, and
the `evaluation/run.sh` launcher when the user's scope includes official
evaluation on the cluster. Never create an Arena experiment or dispatch a
worker for this setup. Experiments are for policy work: every completed Develop
run goes to official evaluation, which setup cannot satisfy. This exception
covers setup only; an experiment's cluster training and development
evaluation still run through the developer.

### Dispatch Boundary

For worker-owned experiment implementation, debugging, testing, training,
evaluation, cluster execution, or artifact production:

1. Inspect existing experiment state and relevant artifacts.
2. Develop a falsifiable plan with the user, including constraints, evidence,
   evaluation criteria, expected artifacts, and open questions.
3. Keep the experiment in DRAFT until the user approves proceeding or clearly
   asks to proceed.
4. Start development through Arena with exactly one `move_experiment` call to
   `column="DEVELOP"`. Use the optional `message` to add the approved
   assignment to the experiment conversation.
5. Return control immediately after the move. Arena runs evaluation and the
   judge review automatically.

Every completed Develop run goes to official evaluation of the experiment's
`policy-bundle`, so create experiments only for policy work that hands off a
candidate. Slurm setup is the manager-owned exception described above.

User messages, worker final responses, judge replies, and Arena notices form a
shared experiment conversation. Each worker receives its saved history when it
starts.
Evaluation accepts the same history and ignores its prose; project scripts and
settings control official evaluation.

Require the developer to run and document its own development evaluation using
the project's native evaluator: smoke checks plus a matched parent or baseline
comparison when applicable under project guidance, at an appropriate budget.
Use development seeds separate from the official protocol and label bounded
checks clearly. The developer must complete this evidence before handing off
the final candidate in the experiment's real `policy-bundle` directory and a
report; official evaluation does not replace it.
Require regular inference files and real directories throughout the handoff
path and contents; linked handoffs and linked assets are rejected. Export or
copy the final files so Git and Git LFS can track their contents.
After development finishes, Arena runs official evaluation through its managed
code runner, without an evaluator agent, and a read-only judge then reviews the
evaluated candidate. Only that official receipt may supply final Arena metrics.

Never perform worker-owned work locally, launch a generic subagent, or call a
worker backend directly. Manager-owned configuration work, Slurm setup, and
Arena operations below do not require worker dispatch.
Repository documentation and workflow-guidance maintenance requested outside an
experiment can be handled directly; do not create a policy worker solely for it.

### Fail-Closed Rule and Lifecycle

If Arena is unavailable or cannot dispatch the required worker, report the
blocker and stop the worker-owned experiment work. Do not fall back to
implementing, debugging, testing, training, evaluating, running cluster work,
or producing experiment artifacts yourself. Slurm setup is manager work, not
such a fallback. You may directly diagnose or repair Arena when that
operational work is requested; its unavailability does not prevent the Arena
operations workflow below.

Use Arena for experiment status and lifecycle changes. Do not poll running jobs
or manually advance the pipeline unless the user explicitly requests status or
recovery. Move, block, stop, or retry work only when requested and when the
operation's preconditions are satisfied.

Direct repository work is allowed for configuration-file requests, Slurm setup,
and when the user clearly requests work outside the experiment workflow. Do
not reinterpret an experiment task as permission for the manager to implement
it.

Read [arena-lifecycle.md](references/arena-lifecycle.md) before experiment
creation, lifecycle operations, delegation prompts, status, or recovery.
Treat current Arena tool schemas and responses as authoritative for available
capabilities, identifiers, state, and configured experiment metrics. Use
`list_experiment_metrics` instead of assuming a fixed KPI set.

## Arena Operations

Handle requested setup, runtime configuration, MCP client configuration, health,
logs, and service troubleshooting directly. These are manager-owned operational
tasks, not worker-owned policy implementation or training. An operations request
does not authorize unrelated experiment lifecycle changes.

1. Establish the process working directory and nearest ancestor containing
   `.arena/`. Arena uses that project root to scope experiments, subagents,
   and artifact paths. Git boundaries do not select projects.
2. Find the active configuration through `AGENT_CONFIG`. The default is
   `$AGENT_ROOT/config.yaml`, but path overrides may select another file.
3. Establish `AGENT_ROOT` and the exported `AGENT_*` paths. The default root is
   `~/.inventory-agent`. Inspect only named non-secret path settings.
4. Read [configuration-and-scope.md](references/configuration-and-scope.md)
   before changing runtime configuration or state paths, or handling secret
   configuration setup without accessing values.
5. Read [cli-and-projects.md](references/cli-and-projects.md) for commands,
   project setup, and manager MCP configuration; read
   [dashboard-and-logs.md](references/dashboard-and-logs.md) for health,
   Dashboard access, and logs.
6. Use `inventory-arena --help` and subcommand help as the live source of truth
   when installed behavior differs from this skill.

## Safety and Ownership

- Never inspect, print, request, populate, or replace secret values. Inventory
  Agent may add empty placeholders and comments to its configured `.env`; the
  user must populate values. Do not dump environment variables or configuration
  that could expose credentials.
- Never bypass owning services or edit experiment or subagent registry files
  directly. Use the CLI, Dashboard, or Arena MCP tools that own those records.
- Never modify installed Inventory Agent package files during runtime.
- Put project instructions in repository `AGENTS.md` and reusable project
  workflows in `.agents/skills/`.
- Treat logs and worker output as potentially sensitive even though application
  logging excludes prompts, responses, secrets, and payload bodies.

## Related Skills

- For Inventory Lab work, route policy implementation and development evaluation
  to the installed `inventory-policy-development` skill through Arena's linked worker
  jobs. Other projects use their own domain guidance. Development provides
  its own validation evidence, a report, and a final candidate at
  `<experiment.run_dir_path>/policy-bundle` under shared project evaluation
  settings. After that job completes, Arena invokes the project runner
  through its built-in process backend, without an evaluator agent. The installed
  runner owns the tool-specific command and can be customized for remote
  execution. Arena validates a generic result receipt.
- Use `run-slurm-cluster` yourself for Slurm onboarding and launcher setup.
  Route an experiment's cluster training and development evaluation to it
  through the developer worker.
- Use `sequential-decision-analytics` for relevant conceptual analysis.
