---
name: build-new-plan
description: Convert a user-provided source file, such as a review, spec, issue list, or design note, into a fresh executable phased PLAN.md for inventory-lab. Use when the user invokes /build-new-plan or asks to replace PLAN.md with a new phased development plan based on a file, especially before running /implement-whole-plan.
---

# Build New Plan

Create a fresh `PLAN.md` from one source file. Do not implement the plan, run
phase work, launch sub-agents, commit, push, or modify files other than
`PLAN.md` unless the user explicitly asks.

This skill exists to prepare `PLAN.md` for `.cursor/skills/implement-whole-plan/SKILL.md`.
The output must satisfy that skill's plan-contract lint exactly.

## Inputs

The user must provide one input file path, for example:

```text
/build-new-plan loop-review.md
```

If the input path is missing, ambiguous, unreadable, a directory, or outside the
repo, ask for a file path before editing.

## Required Reads

Before editing:

1. Read `docs/agent_governance.md`.
2. Read `.cursor/skills/implement-whole-plan/SKILL.md`, especially "Step 1.
   Lint PLAN.md Contract".
3. Read the input file in full, or enough to cover every high/medium priority
   finding and requested change if the file is large.
4. Read current `PLAN.md` only to understand what will be replaced.
5. Run `git status --short` and preserve unrelated dirty work.

Skip environment verification unless the user asks for it. This is a planning
and document-generation task only.

## Replacement Policy

Rewrite `PLAN.md` as a new plan derived from the input file.

- Remove completed work, old roadmap phases, historical status notes, and prior
  approval gates from the previous `PLAN.md`.
- Do not preserve completed phases from the old plan.
- Do not mark any generated phase `complete`.
- Default all generated phases to `pending`.
- Set the top `Current Phase` block to the first generated phase.
- If the input file contains already-completed work mixed with requested future
  work, include only future implementation work unless the user explicitly asks
  to preserve completed items.
- Keep governance, simulator, seed, redaction, GPU, and artifact-contract
  constraints intact. Never turn governance stop conditions into ordinary tasks.

## Plan Shape

`PLAN.md` must use this structure:

````markdown
# Plan

## Current Phase

**Current Phase:** Phase 0 - <title>

**Status:** pending

**Next Phase:** Phase 1 - <title> | None

**Approval Gate:** User has approved this generated phased plan only when they
ask to run `/implement-whole-plan`.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- <other repo docs or skill files every phase needs>

## Phase 0 - <Title>

**Goal:** <one concrete outcome>

**Status:** pending

**Scope:**

- <bounded scope item>

**Phase-specific reads:**

- `<path>`

**Expected write surfaces:**

- `PLAN.md`
- `<concrete file, directory, module, or test path>`

**Implementation order:**

1. <ordered implementation step>

**Validation commands:**

```bash
<exact command>
```

**Acceptance checks:**

- <observable, testable condition>
````

Allowed status values are exactly `pending`, `in_progress`, `complete`, and
`blocked`. Use only sequential `## Phase N - ...` headings starting at phase 0.
Do not skip phase numbers.

## Phase Design Rules

Transform the input file into phases using these priorities:

1. High priority findings become earlier phases than medium priority findings.
2. Put contract/schema/model changes before producers and consumers that depend
   on them.
3. Put workflow/CLI behavior before skill/runbook updates that describe that
   behavior.
4. Keep each phase small enough for one `implement-whole-plan` sub-agent to own.
5. Prefer phases that each have one clear owning contract and bounded write
   surfaces.

Each phase must include:

- a concrete `Goal`
- bounded `Scope`
- exact repo paths in `Phase-specific reads`
- concrete files/directories/modules/tests in `Expected write surfaces`
- ordered implementation steps
- exact validation commands in fenced `bash` blocks
- acceptance checks that can be verified from code, tests, docs, or artifacts

When the input recommends changing a contract, include regression tests for both
the allowed behavior and a nearby forbidden behavior. When the input recommends
changing generated artifact behavior, include producer/consumer parity checks and
fail-closed validation.

## Required Reads Selection

Always include:

- `docs/agent_governance.md`
- `.cursor/skills/start-phase/SKILL.md`
- `.cursor/skills/finish-phase/SKILL.md`

Also include the relevant domain docs based on the input:

- Discovery contracts or agent workflows:
  `docs/algorithmic-discovery/discovery-subsystem.md`,
  `docs/discovery_operations.md`, `docs/agent_roles_and_routing.md`, and
  `docs/multi-agent-architecture.md`.
- Researcher UI or launch flows:
  `docs/researcher_ui_contract.md`.
- Simulator-facing, action, observation, reward, cost, KPI, graph, or seed
  behavior:
  `docs/math_appendix.md`, `docs/simulator_tests.md`,
  `docs/data_contract.md`, and `docs/config_schema.md`.
- Training or checkpoint work:
  `docs/training_rules.md`.

Only include docs that are relevant to at least one generated phase.

## Validation Command Defaults

Each phase should include focused validation commands proportional to its write
surfaces. Prefer targeted regressions plus lint for touched files.

For discovery contract and workflow changes, use commands like:

```bash
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m pytest tests/regression/test_discovery_contract_check.py -q
uv run python -m pytest tests/regression/test_discovery_workflow.py -q
uv run python -m ruff check src/inventory_lab/discovery src/inventory_lab/cli.py tests/regression
```

For docs-only or skill-only phases, use commands like:

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
```

Do not invent commands that require hidden credentials, hidden seed IDs, or
unavailable hardware unless the phase explicitly documents the environment gate
and blocking condition.

## Quality Bar

Before writing `PLAN.md`, verify internally that every input high/medium
priority actionable item is either assigned to a phase or intentionally omitted
because it is duplicate, out of scope, already complete, or requires human
modeling approval.

Before finishing:

1. Re-read `PLAN.md`.
2. Check that the top block and every phase satisfy the implement-whole-plan
   contract.
3. Run `git diff --check -- PLAN.md`.
4. Report that the skill created or updated only `PLAN.md`, unless the user
   explicitly requested additional files.

If the input cannot be converted into implementable phases without a risky
assumption, stop and ask a concise question instead of writing a vague plan.
