# Contributing

Inventory Lab is a `uv` workspace with two primary projects:

- `agent/` contains Inventory Agent and its frontends, services,
  subagent orchestration, and bundled skills.
- `inventory-lab/` contains the simulator, Gymnasium and TorchRL adapters,
  evaluation utilities, training support, examples, and configuration.

Keep simulator semantics in `inventory-lab/src/sim/`. Assistant code,
environment adapters, policies, and examples should consume those semantics
rather than redefining transitions, costs, rewards, feasibility, demand, lead
times, or KPIs.

## Set Up the Workspace

From the repository root:

```bash
uv python install 3.11
uv sync --all-extras
```

Create a dedicated branch for one coherent change. Preserve existing worktree
changes and avoid committing generated results, experiment artifacts, caches,
or local secrets.

## Validate Inventory Lab

Run the package checks from the repository root:

```bash
uv run --directory inventory-lab --extra dev python -m ruff check src tests examples
uv run --directory inventory-lab --extra dev python -m mypy src
uv run --directory inventory-lab --extra dev python -m pytest --collect-only -q
uv run --directory inventory-lab --extra dev python -m pytest tests/unit -q
```

Use focused tests while iterating, then run the package-level checks relevant to
the final change. GPU, multi-GPU, performance, and live-service tests require
matching hardware or services and may be expensive.

## Validate Inventory Agent

Run:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest
```

Changes to commands, configuration, frontends, services, subagents, skills, or
operator workflows should include focused tests and documentation updates.

## Validate the Workspace

For changes spanning both projects, run the shared lint command in addition to
the package-specific checks:

```bash
uv run ruff check inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests
```

## Submit a Pull Request

### Component Inventory

The Check Component List workflow regenerates `COMPONENTS.md` on every PR to
`main`. Its `Component inventory` check fails if the committed file differs.
To update it, run:

```bash
uv run --no-project python .github/scripts/scan_components.py
```

Commit the resulting `COMPONENTS.md` with your PR. The workflow also uploads
the generated file as the `component-inventory` artifact. Registry metadata
is fetched live, so upstream license changes may require an inventory refresh.
The workflow never commits changes or creates PRs. Keep `Component inventory`
required in the `main` ruleset to block merges with a stale inventory.

### Review Checklist

Before opening a pull request:

1. Confirm the diff contains only the intended change.
2. Run the relevant lint, type, and test commands.
3. Update documentation for public behavior or workflow changes.
4. Describe what changed, why it changed, and which checks passed.
5. Call out any checks that could not run and any remaining risk.

The pull request title and description become durable project history and may
be used for the squashed commit message.
