# AGENTS.md

Guidance for coding agents working in `agent/`.

The `agent` package implements Inventory Lab Assistant, the agent system that
coordinates experiment planning, research, development, evaluation, reporting,
and self-improvement for `inventory-lab`.

## Architecture

Use **Inventory Lab Assistant** for the overall agent system and user-facing
product. Use **manager agent** for the central DeepAgents loop that coordinates
experiment work. Use **developer subagent** or **coding agent developer** for
external ACP-compatible coding agents.

Inventory Lab Assistant is organized around frontends, a manager agent loop,
services, registries, and external subagents:

- Frontends include ACP, TUI, one-shot execution, LangGraph Agent Server, and
  eventually Web. VS Code and ACPx connect through the ACP frontend.
- The manager agent loop is implemented with DeepAgents. It interacts with the
  user, writes and updates experiment plans, coordinates subagents, evaluates
  evidence, and writes final experiment reports.
- The sub-agent service manages external workers from spawn to termination. It
  supports AIQ API researchers and ACP stdio developer agents such as Codex,
  Claude, dcode, Cursor, OpenCode, or similar tools.
- The sub-agent registry persists execution-oriented state: job identifiers,
  status, backend type, launch metadata, task context, process or API handles,
  report paths, and returned results.
- The experiment service owns active and historical experiment state. It records
  lifecycle status, parentage, plan paths, research and developer job links,
  source directories, run directories, and report paths.
- The experiment registry persists experiment-oriented state. The manager agent
  should read and write experiment state through the experiment service rather
  than bypassing that service boundary.

The assistant is designed to be self-evolving. It may capture reusable lessons
from completed experiments, failures, tool usage, and user feedback as durable
skills under `src/skills/`. Treat persistent skills as reusable agent knowledge
that can be created, refined, and reused across future tasks.

For the detailed target architecture, read
`../docs/inventory_lab_assistant_architecture.md`.

## Subagent Delegation

Subagent delegation is fire-and-forget. When you dispatch a task to a subagent
such as a researcher or developer, it is no longer your responsibility to track
its progress. Do not poll for completion. The runtime will wake the manager
agent when the job finishes; only then should it call `get_subagent_job` to
retrieve the result.

The subagent service is the only component that should talk directly to
configured subagents. Other code routes subagent work through the subagent
service. Keep coding delegation to ACP-compatible agents and research
delegation to AIQ servers behind that durable service boundary.

## Experiment Process

Inventory Lab Assistant runs policy discovery experiments as stateful records.
Each experiment moves through this lifecycle:

```text
DRAFT -> RESEARCH -> DEVELOP -> EVALUATE -> SUCCESS or FAIL
```

Evaluation can also send the experiment back to `DEVELOP` with an updated plan,
or back to `RESEARCH` when more research is needed.

Each experiment record tracks:

- `id`: stable experiment identifier.
- `name`: human-readable experiment name.
- `status`: current lifecycle status.
- `parent_id`: optional parent experiment for forks or follow-up runs.
- `researcher_jobs`: research tasks that informed the plan.
- `developer_job`: current or most recent implementation task.
- `plan_md_path`: Markdown plan for the experiment.
- `src_dir_path`: source directory containing experiment code.
- `run_dir_path`: run directory containing generated outputs.
- `report_md_path`: final lab report markdown path.

Operational rules for assistant-managed experiments:

- `DRAFT` starts with user and manager-agent planning. The draft plan records
  goal, constraints, approach, evaluation criteria, expected artifacts, and open
  questions. Register the draft with a name, slug, repository root, and optional
  parent. The experiment service creates and records the standard source, plan,
  run, and report paths. A draft should not claim implementation or evaluation
  progress.
- When the draft plan is ready, the manager dispatches researcher subagents.
- `RESEARCH` gathers information needed to make the plan credible. Save
  researcher reports to disk and update `plan.md` before moving to development
  or dispatching more research.
- `DEVELOP` dispatches the developer subagent. Track the execution thread, last
  run, job status, and result so the manager can resume or audit the work.
- `EVALUATE` answers whether the goal is met using simulator behavior,
  repository workflows, metrics, and artifacts as the source of truth.
- `SUCCESS` and `FAIL` are both terminal completed states. Both produce a final
  lab report describing the goal, plan, research context, implementation,
  evaluation evidence, result, and follow-up work.
- When the final report is written, remove `plan.md`.

For the detailed process, read `../docs/agent_experiment_process.md`.

## Code Layout

- `src/assistant/`: manager agent construction, prompts, memory, and graph
  wiring.
- `src/frontends/`: ACP, TUI, one-shot, and LangGraph entry points.
- `src/subagents/`: subagent service, registry, middleware, events, models, and
  backend integrations.
- `src/utilities/`: shared utility helpers such as the event bus and AIQ client.
- `src/skills/`: durable assistant skills and skill assets.
- `tests/`: focused assistant unit tests.

Most application logic should live either in the manager agent loop or in the
service/registry architecture. The manager agent decides what should happen. A
service owns how that operation is performed, persisted, and reported.

Services are backed by registries for persistence. A registry is a service's
private persistence boundary. The owning service class is the only runtime class
that should talk directly to its registry. Frontends, middleware, the manager
agent, other services, and backends must route through the service API rather
than reading or writing registry state directly.

Services that own durable or external work must provide explicit startup and
shutdown hooks. Startup must reconcile the service's own persisted state before
the service accepts new work. Shutdown must close external connections, cancel
local tasks, and leave persisted state in a recoverable form.

Every service must provide a `from_config` constructor that builds the service
from its validated configuration elements. `Application` should use these
constructors during bootstrap so service wiring stays centralized.

## Local Development Commands

Use `uv` from the repository root:

```bash
uv sync --directory agent --extra dev
uv run --directory agent python -c "import inventory_lab_assistant"
```

Run checks before finishing assistant code changes:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest
```

Useful focused checks:

```bash
uv run --directory agent python -m pytest tests/test_subagent_service.py -q
uv run --directory agent python -m pytest tests/test_acp.py -q
uv run --directory agent python -m pytest tests/test_agent.py -q
uv run --directory agent python -m pytest --collect-only -q
```

Live-service tests and AIQ-backed tests require matching credentials and
runtime. Do not run broad live-service checks unless the task calls for them or
the environment clearly supports them.

## Working Rules

- Keep assistant orchestration in `agent/`; keep simulator semantics in
  `inventory-lab/src/sim/`.
- Prefer service APIs over direct registry access.
- Route external subagent work through the subagent service.
- Keep event bus usage decoupled: services publish lifecycle events, frontends
  or other services decide how to react.
- Add or update focused tests when changing frontends, services, registries,
  middleware, backend handling, prompt construction, or durable job behavior.
- Update docs when a public command, frontend workflow, event contract, service
  boundary, or experiment lifecycle behavior changes.
