# AGENTS.md

Guidance for coding agents working in `agent/`.

The package provides Arena, the service runtime used by external manager
agents. Arena owns experiment and subagent services, judge automation, the
Dashboard, API, event bus, and manager-facing MCP tools. It does not contain an
interactive manager, chat frontend, or manager sandbox.

## Architecture

- `src/agent/`: the isolated DeepAgents judge, its prompt, model, and middleware.
- `src/services/`: experiment, subagent, judge-inbox, API, MCP, registry, and event-bus boundaries.
- `src/cli/`: Click commands for Arena operation, project initialization, diagnostics, configuration, and AIQ.
- `src/project_template/`: repository guidance, skills, and agent-specific MCP configuration installed into projects.
- `tests/`: focused unit and service tests.

External managers connect to Arena through `/mcp`. The repository-installed
`inventory-agent-manager` skill owns the manager contract. Developer agents run
as managed ACP subprocesses; researchers may run through AIQ.

The judge is isolated from manager conversations. It reviews completed jobs,
returns structured decisions, and uses a read-only repository backend with
write access limited to plans. The judge inbox persists and applies decisions
through owning services.

Services backed by registries must keep those registries private. Other
components use service methods. Services that own durable or external work
must provide explicit startup, reconciliation, and shutdown behavior.

## Local Development

Run from the repository root:

```bash
uv sync --directory agent --extra dev
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest
```

Use focused tests while iterating. Live AIQ tests require matching credentials
and infrastructure.

## Working Rules

- Keep orchestration services in `agent/` and simulator semantics in `inventory-lab/`.
- Route experiment and subagent state changes through their owning services.
- Route external worker execution through `SubagentService`.
- Keep the event bus decoupled: publishers report lifecycle changes and consumers decide how to react.
- Update focused tests and documentation when changing public commands, configuration, MCP tools, service behavior, or project initialization.
