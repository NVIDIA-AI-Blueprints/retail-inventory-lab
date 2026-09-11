# AGENTS.md

Guidance for coding agents working at the repository root.

This repository is a `uv` workspace with two primary projects:

- `agent/`: the Inventory Lab Assistant, including ACP/TUI/LangGraph
  frontends, the DeepAgents manager loop, services, registries, external
  subagent orchestration, and reusable assistant skills.
- `inventory-lab/`: the Python package for the multi-echelon, multi-SKU
  inventory simulator, Gymnasium/TorchRL environment adapters, training
  utilities, tracking, examples, and Monte Carlo evaluation.

When editing files under `agent/`, read and follow `agent/AGENTS.md`.
When editing files under `inventory-lab/`, read and follow
`inventory-lab/AGENTS.md`.

`workspace/` is a local reference `AGENT_ROOT` used to launch the assistant
with synthetic experiment and subagent data for development and Dashboard
testing. Treat it as a development harness rather than product source.
Committing changes under `workspace/` is discouraged unless the task explicitly
targets that reference workspace.

If a change touches both projects, follow both scoped files and keep the service
or package boundary explicit. Do not move simulator semantics into the
assistant, examples, or environment adapters.

## Cross-Repository Rules

- Keep changes scoped to the task and follow the existing module boundaries.
- Prefer existing patterns and helper APIs over new abstractions or
  dependencies.
- Add or update focused tests when changing behavior.
- Use `uv` for local development commands.
- If CUDA is unavailable inside the sandbox, retry GPU discovery and a tiny allocation with `sandbox_permissions="require_escalated"` before concluding GPUs are unavailable.
- Do not edit generated benchmark outputs, local experiment artifacts, caches,
  or large result files unless the task explicitly asks for that.
- Update documentation when a public command, config shape, example workflow,
  assistant workflow, or library API changes.
- Inventory Lab scenario bundles own simulator truth. Standalone callers pass
  runtime, policy, protocol, tracking, and output inputs separately; managed
  composition belongs to assistant-owned RunSpecs. Do not restore the removed
  composite experiment configuration path.

## Shared Commands

Install or refresh the workspace from the repository root:

```bash
uv python install 3.11
uv sync --all-extras
```

Run broad formatting and lint checks from the repository root:

```bash
uv run ruff check inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests
```

Use the package-specific commands in `agent/AGENTS.md` and
`inventory-lab/AGENTS.md` for type checks, tests, examples, and focused
validation.

## Contributing Process

- Make changes on a dedicated branch or fork. Keep each branch scoped to one
  coherent change so the pull request is easy to review.
- Run the relevant local checks before opening a pull request. Prefer focused
  checks while iterating, then run package-level lint, type-check, and tests for
  the code you changed.
- Ensure all tests pass locally or clearly document any checks that could not be
  run and why.
- Open a pull request against `main` with a concise summary of the change, the
  validation commands that passed, and any remaining risks or follow-up work.
  The pull request title and description will be used to create the squashed
  commit message, so write them as durable project history.
