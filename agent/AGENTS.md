# AGENTS.md

Guidance for coding agents working in `agent/`.

The `agent` package implements Inventory Agent, the agent system that
coordinates experiment planning, research, development, evaluation, reporting,
and self-improvement for `inventory-lab`.

## Architecture

Use **Inventory Agent** for the overall agent system and user-facing
product. Use **manager agent** for the central DeepAgents loop that coordinates
experiment work. Use **developer subagent** or **coding agent developer** for
external ACP-compatible coding agents.

Inventory Agent is organized around frontends, a manager agent loop,
services, registries, and external subagents:

- Frontends include ACP, TUI, and one-shot execution. VS Code and ACPx connect
  through the ACP frontend.
- `AssistantApplication` owns the manager checkpointer and assistant
  frontends. It obtains workflow tools from the separately running Arena over
  MCP.
- `ArenaApplication` owns workflow services, judge automation, the API,
  Dashboard, event bus, and judge checkpointer.
- The API service owns the FastAPI/Uvicorn server, read-only Dashboard,
  experiment query endpoints, health checks, and application event stream.
- The manager agent loop is implemented with DeepAgents. It interacts with the
  user, writes and updates experiment plans, starts the first experiment job,
  explains persisted state, and helps recover blocked work.
- The judge agent is an isolated DeepAgents loop. It reviews completed
  experiment jobs, returns structured decisions, and never shares manager
  threads or sends unsolicited frontend messages. The judge inbox applies its
  decisions through the owning services.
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
`../docs/agent/architecture.md`.

## Subagent Delegation

Subagent delegation is fire-and-forget. When you dispatch a task to a subagent
such as a researcher or developer, it is no longer your responsibility to track
its progress. Do not poll for completion. The runtime judge reviews linked jobs
when they finish and applies the next experiment actions through core services.
The manager can inspect those persisted results during a later user turn.

The subagent service is the only component that should talk directly to
configured subagents. Other code routes subagent work through the subagent
service. Keep coding delegation to ACP-compatible agents and research
delegation to AIQ servers behind that durable service boundary.

## Code Layout

- `src/agent/`: manager and judge construction, prompts, memory, and graph
  wiring.
- `src/services/`: API, experiment, query, and subagent service packages,
  including the durable judge inbox, shared event-bus lifecycle, registry
  persistence, middleware, execution, and read models.
- `src/cli/`: Click command routing, initialization, diagnostics, and live
  status.
- `src/frontends/`: ACP, TUI, and one-shot entry points.
- `src/helpers.py`: small general-purpose helpers shared across components.
- `src/skills/`: durable assistant skills and skill assets.
- `src/project_template/`: static project scaffold, including developer skills
  copied into new projects.
- `tests/`: focused assistant unit tests.

Most application logic should live in an agent decision loop or in the
service/registry architecture. Agents decide what should happen. A service owns
how that operation is performed, persisted, and reported.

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
from its validated configuration elements. `ArenaApplication` should use these
constructors during bootstrap so service wiring stays centralized.

## Local Development Commands

Use `uv` from the repository root:

```bash
uv sync --directory agent --extra dev
uv run --directory agent python -c "import inventory_agent"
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
uv run --directory agent python -m pytest tests/test_manager.py -q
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
