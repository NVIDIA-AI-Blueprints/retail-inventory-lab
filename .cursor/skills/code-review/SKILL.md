---
name: code-review
description: Run an evidence-grounded inventory-lab code review for correctness, simulator semantics, GPU hot-path compliance, tests, and bloat. Use when the user asks for code review, review findings, /code-review parity, or a phase diff audit.
---

# Code Review

Review the codebase for correctness, GPU compliance, test adequacy, and unnecessary bloat. Do not implement fixes.

## Scope

Default scope is `src/`, `tests/`, and phase-relevant files under `configs/`.

Accept user-provided scope hints:
- `--paths <glob>` restricts reviewed files.
- `--diff <ref>` restricts to files changed vs a base ref.
- A bare subdirectory maps to `src/inventory_lab/<name>/`, matching tests, and related configs/docs.

Capture:
- `git rev-parse --short HEAD`
- `git rev-parse --abbrev-ref HEAD`
- diff base if supplied
- files in scope

## Tooling Pass

Run first and treat failures as evidence:

```
python -m ruff check src/ tests/
python -m ruff format --check src/ tests/
python -m pytest --collect-only -q
```

If `--diff <base>` was supplied, also run `git diff --stat <base>...HEAD`.

Classify:
- test collection failure: HIGH
- ruff syntax errors: HIGH
- other ruff check errors: MEDIUM
- format drift: NIT
- environment unavailable: MEDIUM, then continue with static review

## Context Loading

Always read `AGENTS.md` or `CLAUDE.md` and `PLAN.md`.

Read docs only when their area intersects scope:
- `docs/math_appendix.md` for `src/inventory_lab/sim/`
- `docs/config_schema.md`, `docs/data_contract.md`, `configs/networks/COMPILED_GRAPH_SPEC.md` for graph/config scope
- `docs/simulator_tests.md` for tests
- `docs/training_rules.md` for training

Read repo skills when relevant:
- `.cursor/skills/topology-config-wiring-audit/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`
- `.cursor/skills/scaled-network-validation-runbook/SKILL.md`

## Review Method

Use discovery, verification, classification.

1. Discovery: use `rg` to find candidate patterns and record raw hits.
2. Verification: read nearby code around each candidate before judging.
3. Classification: assign severity only after verification. Every cited line in the final report must have been read.

If the user explicitly asks for delegated or parallel review and subagents are available, split these lanes across subagents. Otherwise perform the same lanes locally:

- P0 topology/config wiring
- P1 simulator contract and MDP formulation
- P2/P3 GPU correctness and single-GPU throughput
- P4 test coverage and automation readiness
- P5 bloat and abstraction

## Severity

- BLOCKER: violates simulator contract or silently changes MDP semantics.
- HIGH: correctness regression, hot-path GPU violation, or test collection failure.
- MEDIUM: design issue, coverage gap, non-hot-path performance risk, or unconfirmed risk needing investigation.
- NIT: style, naming, formatting, comment quality.

Write BLOCKER findings under a `HIGH — [BLOCKER]` heading so downstream fix workflows pick them up first.

## Required Output File

Write `code-review.md` at repo root:

```
# Code Review — <date>

## Reproducibility
- Git SHA: <abbrev>
- Branch: <name>
- Diff base: <ref or none>
- Scope: <resolved scope>
- Files reviewed: <count>
- Review lanes: P0 topology, P1 contract, P2/P3 gpu, P4 tests, P5 bloat
- Tooling: ruff <ver>, pytest <ver>

## Top 3 to fix first
1. <title> — <why>

## Tooling output
<summary>

## Findings
### HIGH — [BLOCKER] <title>
- **Files:** <paths>
- **Evidence:**
  - `<file>:<line>` — <snippet>
- **Risk:** <one sentence>
- **Suggested fix:**
```diff
- old
+ new
```

## Strengths
- <patterns worth keeping>

## Clean areas
- <areas with no findings>
```

Order findings as BLOCKER, HIGH, MEDIUM, NIT. If none exist, write `None.` in the section.

## Chat Summary

After writing `code-review.md`, report:
- counts per severity
- which review lanes produced findings
- whether scaled-network/config checks were included
- tooling pass status
- path to `code-review.md`
