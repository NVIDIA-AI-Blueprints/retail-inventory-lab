# P0 Vulture Dead-Code Analysis Plan

## Goal

Add Vulture to the Inventory Agent's required checks so unused private code is
reported alongside the existing Ruff, mypy, and pytest checks. Configure the
analysis to catch 60%-confidence findings such as unused functions without
turning framework-discovered callbacks, schema fields, fixtures, and protocol
implementations into recurring noise.

## 1. Add the Development Dependency

Add a pinned Vulture dependency to the Inventory Agent development dependency
group and update the `uv` lockfile. Keep the dependency scoped to development;
Vulture is not required by the agent at runtime.

## 2. Configure the Analysis

Add a `[tool.vulture]` section to `agent/pyproject.toml` that:

- analyzes the Inventory Agent source and tests;
- uses `min_confidence = 60` so unused private functions are detected;
- sorts findings by size;
- ignores conventional pytest test names;
- includes a repository-owned whitelist for verified implicit entry points.

Prefer configuration in `pyproject.toml` over duplicating command-line options
between local and CI execution.

## 3. Establish a Reviewed Baseline

Run Vulture against the configured paths and review every initial finding.
Delete genuinely unreachable or unused code. Add an item to the whitelist only
after confirming that it is referenced implicitly by a framework or required
by an interface.

Expected false-positive categories include:

- DeepAgents and LangChain middleware hooks;
- ACP and TUI callbacks;
- Click command handlers;
- FastAPI route functions;
- pytest fixtures and hooks;
- Pydantic fields, TypedDict keys, and enum members;
- protocol implementations and intentionally unused callback parameters.

Keep the whitelist narrow and grouped by ownership reason. Do not use broad
name patterns merely to make the initial check pass. Treat future whitelist
growth as code review requiring the same justification.

## 4. Add the CI Check

Add the configured Vulture command to the Agent pull-request workflow after
Ruff and mypy. The check should fail on new findings and use the same `uv`
environment and configuration as local development.

Start with CI enforcement rather than a pre-commit hook. Reconsider a local
hook only if developers routinely discover dead code too late in the pull
request cycle.

## Tests

Add a small fixture or focused test proving that the configured check:

- reports an unused private function;
- accepts a representative framework callback listed in the whitelist;
- does not depend on globally installed tools;
- returns success for the reviewed Agent source and test baseline.

Avoid tests that duplicate Vulture's own behavior broadly. The repository test
should protect its configuration, invocation, and whitelist wiring.

## Validation

Run:

```bash
uv sync --all-extras
uv run --package inventory-agent python -m vulture
uv run --package inventory-agent python -m ruff check agent/src agent/tests
uv run --package inventory-agent python -m mypy
uv run --package inventory-agent python -m pytest agent/tests
```

Confirm that temporarily adding an unused private function causes the Vulture
check to fail, then remove the temporary code before committing.

## Non-Goals

- Replacing Ruff, mypy, or pytest.
- Treating every Vulture report as proof that code is removable.
- Adding Vulture to the Inventory Lab simulator package in this first pass.
- Enabling a pre-commit hook before CI experience shows that one is useful.
- Suppressing findings with an unreviewed generated whitelist.
