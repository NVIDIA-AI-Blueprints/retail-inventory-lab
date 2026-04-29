---
name: code-review
description: Run an evidence-grounded inventory-lab code review for correctness, simulator semantics, GPU hot-path compliance, tests, and bloat. Use when the user asks for code review, review findings, /code-review parity, or a phase diff audit.
---

# Code Review

Review the codebase for correctness, GPU compliance, test adequacy, and
unnecessary bloat. Do not implement fixes. This workflow is the authoritative
body for the Claude `/code-review` command.

## Step 0. Parse arguments and set scope

Default scope is the full `src/` and `tests/` trees plus phase-relevant files
under `configs/`.

User arguments may override the default. Accept any of:

- `--paths <glob>` - restrict scope to files matching the glob; repeatable.
- `--diff <ref>` - restrict scope to files changed vs `<ref>`, for example
  `--diff main`.
- A bare subdirectory name - interpret as `src/inventory_lab/<name>/` plus
  matching tests under `tests/` and directly related configs/docs.

If arguments are empty, use the full default scope. Record the resolved scope
explicitly so the report header can cite it.

Capture for the reproducibility header:

- `git rev-parse --short HEAD`
- `git rev-parse --abbrev-ref HEAD`
- diff base if `--diff` was supplied
- count of files in scope

## Step 1. Tooling pass

Run these commands first and treat their output as ground-truth tooling signal.
They are review evidence, not a replacement for the final closeout gate that
`/code-fix` runs after edits:

```
uv run python -m ruff check src/ tests/
uv run python -m ruff format --check src/ tests/
uv run python -m pytest --collect-only -q
```

If a diff base was supplied, also run:

```
git diff --stat <base>...HEAD
```

Auto-promote tooling failures into findings:

- `pytest --collect-only` failure: HIGH because tests cannot load.
- `ruff check` syntax errors: HIGH.
- other `ruff check` errors: MEDIUM.
- `ruff format --check` failures: NIT.
- If the environment is not active and commands cannot run: one MEDIUM finding,
  then continue with static review.

## Step 2. Lazy context loading

Always read `docs/agent_governance.md` and `PLAN.md`.

Read each of the following docs only when its source area intersects the
resolved scope:

- `docs/math_appendix.md` for `src/inventory_lab/sim/`
- `docs/config_schema.md`, `docs/data_contract.md`, and
  `configs/networks/COMPILED_GRAPH_SPEC.md` for `src/inventory_lab/graph/` or
  `configs/`
- `docs/simulator_tests.md` for `tests/`
- `docs/training_rules.md` for `src/inventory_lab/training/`

Use `PLAN.md` and the scoped configs/tests as the source of truth for scenario
dimensions and active topology. Do not assume baseline dimensions apply to every
review scope.

Read repo skills when relevant:

- `.cursor/skills/topology-config-wiring-audit/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`
- `.cursor/skills/scaled-network-validation-runbook/SKILL.md`

## Step 3. Discovery, verification, classification

Every review lane must follow this three-phase flow. This prevents fabricated
line numbers and hallucinated findings.

- **Discovery.** Run `rg` for candidate patterns and record raw `file:line`
  hits in a scratch list. No judgment yet.
- **Verification.** For each candidate, read nearby code around the hit. Decide
  whether it is a real violation or a justified exception, for example an
  `.item()` inside eval-only logging. Discard candidates that are not real
  violations.
- **Classification.** Only now assign severity using the ladder below. Every
  cited line in a final finding must have been read during verification.

## Step 4. Review lanes

If the user explicitly asks for delegated or parallel review and subagents are
available, split these lanes across subagents. Otherwise perform the same lanes
locally:

- **P0 topology / config wiring.** Read
  `.cursor/skills/topology-config-wiring-audit/SKILL.md`. Verify compiled graph
  data, masks, dimensions, edge topology, SKU eligibility, and effective action
  space `|F|` come from config or compiled graph data, not hardcoded
  assumptions. Verify scaled-scenario coverage exists when topology or graph
  compilation changes.
- **P1 simulator contract / MDP formulation.** Read `docs/math_appendix.md`.
  Verify the transition kernel follows the 10-step order in A.5, state
  variables match A.2/A.9, cost decomposition matches A.6, proportional rationing
  guarantees inventory nonnegativity, wrappers do not redefine semantics, and
  actions/observations are derived from simulator state.
- **P2/P3 GPU correctness and single-GPU throughput.** Read
  `.cursor/skills/gpu-hot-path-review/SKILL.md`. Hot-path violations such as
  `.cpu()`, `.numpy()`, `.item()`, `.tolist()`, per-env Python loops, repeated
  `torch.tensor()` from scalars, `.cuda.synchronize()`, or implicit syncs from
  data-dependent control flow are HIGH in `src/inventory_lab/sim/`, `envs/`, and
  `training/`; MEDIUM elsewhere. Do not flag absence of multi-GPU / DDP /
  multi-node support.
- **P4 test coverage and automation readiness.** Read `docs/simulator_tests.md`.
  If graph/scenario files are in scope, also read
  `.cursor/skills/scaled-network-validation-runbook/SKILL.md`. Verify the
  affected behavior is covered by the right layers: unit, property, smoke,
  regression, and performance. Flag marker or command drift that hides
  scaled-network coverage.
- **P5 bloat and abstraction.** Review for dead code, unreachable branches,
  commented-out blocks, overly deep ABC/Protocol hierarchies, wrapper layers
  duplicating simulator-core logic, modules grown beyond documented scope, and
  config fields declared but never consumed.

### Required finding format from each lane

Each finding should be a single block:

```text
[P<n>][<SEVERITY>] <short title>
files: <comma-separated paths>
evidence:
  <file>:<line> - <verbatim snippet>
  <file>:<line> - <verbatim snippet>
risk: <one sentence>
fix:
- old line
+ new line
```

Lanes that find nothing must say so explicitly and may note unmeasured risks.

## Step 5. Severity ladder

- **BLOCKER** - violates the simulator contract or would silently change MDP
  semantics; cannot merge.
- **HIGH** - correctness regression, hot-path GPU violation, or test collection
  failure.
- **MEDIUM** - design issue, coverage gap, non-hot-path performance, or
  unconfirmed risk that needs investigation.
- **NIT** - style, naming, formatting, comment quality.

When emitting the report, prefix BLOCKER findings with `[BLOCKER]` inside the
heading title but keep the heading severity as HIGH so `/code-fix` parses them
first. NIT findings are written but not auto-fixed.

## Step 6. Merge and write `code-review.md`

Merge lane outputs, dedupe overlapping findings, and write `code-review.md` at
the repository root with this exact layout:

````text
# Code Review - <today's date>

## Reproducibility
- Git SHA: <abbrev>
- Branch: <name>
- Diff base: <ref or "none">
- Scope: <resolved scope>
- Files reviewed: <count>
- Review lanes: P0 topology, P1 contract, P2/P3 gpu, P4 tests, P5 bloat
- Tooling: ruff <ver>, pytest <ver>

## Top 3 to fix first
1. <title> - <one-line why>
2. <title> - <one-line why>
3. <title> - <one-line why>

## Tooling output
<ruff / pytest --collect-only / git diff --stat summary; collapsed if all clean>

## Findings

### HIGH - [BLOCKER] <title>
- **Files:** <paths>
- **Evidence:**
  - `<file>:<line>` - <snippet>
- **Risk:** <one sentence>
- **Suggested fix:**
```diff
- old
+ new
```

### HIGH - <title>
(same shape)

### MEDIUM - <title>
(same shape)

### NIT - <title>
(same shape; brief)

## Strengths
- <patterns worth keeping or copying elsewhere>

## Clean areas
- <areas/modules with no findings>
````

Rules for the file:

- Order: BLOCKER under HIGH heading, then HIGH, MEDIUM, NIT.
- Every cited line must have been read during verification.
- Every suggested fix must be a `diff` block or concrete pseudocode.
- Note when a finding is specific to scaled-topology coverage, config wiring, or
  test-command drift so `/code-fix` can validate the right scenario.
- If no issues exist in a section, write "None." rather than omitting it.

## Step 7. Present results

Print a short chat summary:

- Counts per severity: BLOCKER / HIGH / MEDIUM / NIT.
- Which review lanes triggered findings.
- Whether scaled-network or config/topology checks were included.
- Tooling pass status.
- Path to the output file: `code-review.md`.

Do not implement any fixes. The `code-fix` workflow handles that.
