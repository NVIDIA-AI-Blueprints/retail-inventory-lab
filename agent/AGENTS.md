# AGENTS.md

Guidance for coding agents working in `agent/`.

The package provides Arena, the service runtime used by external manager
agents. Arena owns experiment and subagent services, judge automation, the
Dashboard, API, event bus, and manager-facing MCP tools. It does not contain an
interactive manager, chat frontend, or manager sandbox.

## Architecture

- `src/agent/`: ACP judge orchestration, review instructions, and decision validation.
- `src/services/`: experiment, subagent, judge-inbox, API, MCP, registry, and event-bus boundaries.
- `src/cli/`: Click commands for Arena operation, project initialization, diagnostics, and configuration.
- `src/project_template/`: repository guidance, skills, and agent-specific MCP configuration installed into projects.
- `tests/`: focused unit and service tests.

External managers connect to Arena through `/mcp`. The repository-installed
`inventory-agent-manager` skill owns the manager contract. Developer agents run
as managed ACP subprocesses, and each judge review uses a fresh ACP session.

The judge is isolated from manager conversations. It reviews completed jobs,
reads experiment artifacts, and returns one structured decision. Arena validates
and applies that decision through its services. The judge inbox queues work and
persists recovery boundaries. Judge backend configuration defaults to the
configured developer backend; it is independent of the external manager.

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

Use focused tests while iterating.

## Working Rules

- Keep orchestration services in `agent/` and simulator semantics in `inventory-lab/`.
- Route experiment and subagent state changes through their owning services.
- Route external worker execution through `SubagentService`.
- Keep the event bus decoupled: publishers report lifecycle changes and consumers decide how to react.
- Update focused tests and documentation when changing public commands, configuration, MCP tools, service behavior, or project initialization.
