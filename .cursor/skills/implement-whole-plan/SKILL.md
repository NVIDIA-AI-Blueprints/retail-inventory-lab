---
name: implement-whole-plan
description: Implement every phase in PLAN.md in sequence by linting the plan contract, spawning one sub-agent per phase, then running code-review on the current branch diff and code-fix for senior-quality root-cause fixes. Use when the user invokes `/implement-whole-plan` or asks to execute the whole inventory-lab plan phase-by-phase with start-phase, finish-phase, final review, and fix validation.
disable-model-invocation: true
---

# Implement Whole Plan

Run the complete `PLAN.md` roadmap without collapsing phase boundaries. The
parent agent is only the coordinator; each phase is implemented and validated by
one fresh sub-agent. After all phases are complete, run a final current-branch
diff review with `code-review` and implement actionable senior-quality fixes
with `code-fix` before the final report.

## User Intent

This skill implements this workflow:

> write a skill /implement-whole-plan which spawns a sub-agent for each phase of PLAN.md in sequence so that the plan is implemented in the correct order. Each sub-agent should run the /start-phase skill and be instructed to implement everything in the specific phase. Once completed run /finish-phase skill to test and validate. Once the sub-agent has fully completed a phase then that sub-agent is done and a new sub-agent should be created to implement the next phase.

## Coordinator Rules

- Read `docs/agent_governance.md`, `.cursor/skills/start-phase/SKILL.md`,
  `.cursor/skills/finish-phase/SKILL.md`,
  `.cursor/skills/code-review/SKILL.md`, `.cursor/skills/code-fix/SKILL.md`,
  and `PLAN.md` before launching any sub-agent.
- Never run phase sub-agents in parallel. Launch the next sub-agent only after
  the previous one reports a completed phase with passing finish-phase checks.
- Use one fresh foreground phase-implementation sub-agent per phase. Prefer the
  platform's `worker` role when available; if the platform names the same role
  `generalPurpose` or `default`, use that equivalent. Do not resume a prior
  phase sub-agent for the next phase.
- Treat the user's `/implement-whole-plan` request as approval to proceed through
  phases sequentially and to create parent-owned local checkpoint commits after
  each completed phase, unless the user explicitly disables commits. Give each
  sub-agent explicit approval for only its assigned phase.
- Treat the request as approval to run the final `code-review` and `code-fix`
  workflows after all phases complete. These workflows must review and fix the
  current branch diff before final reporting.
- The parent coordinator owns git. Sub-agents may inspect git state but must not
  stage, commit, push, create PRs, merge, stash, rebase, reset, or revert files.
- Do not push, create PRs, merge, or revert unrelated user changes unless the
  user explicitly asks.
- If a phase fails validation, hits a governance stop condition, or requires a
  modeling/architecture decision not specified in `PLAN.md`, stop the whole
  workflow and ask the user how to proceed.
- Refuse vague phase contracts before launching sub-agents. A whole-plan run is
  allowed to implement a broad roadmap, but each phase must be narrow enough to
  have expected write surfaces, ordered substeps, and exact validation commands.

## Git Discipline

Use git as the phase boundary.

Before launching the first phase sub-agent:

1. Run `git status -sb`, `git diff --stat`, and `git branch --show-current`.
2. If the worktree contains unrelated dirty changes, stop and ask whether to
   preserve them on the current branch, move to a new branch, or defer the whole
   plan. Do not stash or revert without explicit approval.
3. If on `main`, update it with `git pull --ff-only origin main` and create a
   plan branch such as `implement-plan-<short-title>`.
4. If already on a non-main branch, confirm the branch is intended for this
   whole-plan implementation.
5. Record the whole-plan review base before the first phase begins. Prefer the
   branch-point commit with the upstream default branch, for example
   `git merge-base HEAD origin/main`; if unavailable, record the current `HEAD`.
   The final review must use this base to inspect the full current-branch diff.
6. Treat phase checkpoint commits as approved by the whole-plan request unless
   the user explicitly says not to commit. If commits are disabled, use
   non-commit checkpoint mode: after each phase, record the phase-owned file
   list, diff stat, validation evidence, and proposed commit message, then
   continue only if the diff is still limited to completed phase work plus
   `PLAN.md` bookkeeping.

After each sub-agent completes `/finish-phase` successfully:

1. Re-read `PLAN.md`.
2. Run `git status -sb`, `git diff --stat`, and `git diff`.
3. Confirm the diff belongs only to the completed phase plus its `PLAN.md`
   bookkeeping.
4. Run the parent verification gate from Step 4 before checkpointing or launching
   the next phase.
5. If checkpoint commits are approved, stage only the phase-owned files and
   create one commit for the completed phase using a terse message, for example
   `phase 0: define discovery context contract`.
6. If checkpoint commits are disabled, do not stage anything. Record the
   non-commit checkpoint evidence and continue only if the phase boundary is
   clean enough to distinguish from later work.

If a phase is blocked or validation fails, do not create a checkpoint commit
unless the user explicitly asks for a WIP commit. Report the partial diff and
stop.

## Step 1. Lint PLAN.md Contract

Before resolving phase order, lint `PLAN.md` as an executable contract. Stop and
ask for plan alignment before launching sub-agents if any check fails.

Required top block:

- `## Current Phase`
- `Current Phase`
- `Status`
- `Next Phase`
- `Approval Gate`

Allowed status values are exactly `pending`, `in_progress`, `complete`, and
`blocked`. Treat any other value, including `active`, as invalid and tell the
user to use one of the allowed values.

Required phase shape for every `## Phase N - ...` section:

- Sequential numeric phase headings with no gaps.
- `**Goal:**`
- `**Status:** pending|in_progress|complete|blocked`
- `**Scope:**`
- `**Phase-specific reads:**`
- `**Expected write surfaces:**`
- `**Implementation order:**`
- `**Validation commands:**`
- `**Acceptance checks:**`

Phase quality checks:

- `Expected write surfaces` must list concrete files, directories, or modules
  plus `PLAN.md` bookkeeping when applicable.
- `Validation commands` must contain exact shell commands in fenced `bash`
  blocks or unambiguous inline commands.
- If a phase touches many unrelated surfaces without an implementation order,
  stop and ask to split the phase or add ordered substeps.
- Reject phases that ask for placeholders, stubs, fallback paths, fake fixtures,
  mock libraries, or simulated success unless the phase explicitly marks the
  work `INCOMPLETE_IMPLEMENTATION` and blocks before production use.

## Step 2. Resolve Phase Order

Read `PLAN.md` and identify:

- The plan-wide required reads from `## Required Reads For Every Phase`.
- The ordered roadmap phases by their phase headings, for example
  `## Phase 0 - ...`, `## Phase 1 - ...`, and so on.
- The top `## Current Phase` block fields: `Current Phase`, `Status`,
  `Next Phase`, and `Approval Gate`.

The top `Current Phase` marker means the next actionable incomplete phase, not
the most recently completed phase. Start at the first phase at or after that
marker whose roadmap status is not `complete`, and include every later incomplete
phase in numerical order. Skip phases whose roadmap status is already
`complete`.

If the top marker names a completed phase while later phases remain, or if phase
headings are ambiguous or non-sequential, stop and ask the user to clarify the
plan before launching sub-agents.

For each phase, capture:

- Phase number and title.
- Roadmap status.
- Goal.
- Scope bullets.
- Plan-wide required reads.
- Phase-specific reads.
- Expected write surfaces.
- Implementation order.
- Validation commands.
- Acceptance checks.
- Any status or phase gate text.

## Step 3. Launch One Phase Sub-Agent

For the next unresolved phase, launch exactly one fresh foreground
phase-implementation sub-agent using the available worker/general-purpose role.
The prompt must include:

```text
You are implementing exactly one inventory-lab PLAN.md phase: [Phase N - Title].

Read and follow, in order:
1. docs/agent_governance.md
2. .cursor/skills/start-phase/SKILL.md
3. PLAN.md, especially the assigned phase section
4. All plan-wide required reads listed in PLAN.md
5. Any phase-specific reads listed in PLAN.md

Run the start-phase workflow for this assigned phase. The user has approved
implementation for this assigned phase only.

Implement everything required by the assigned phase scope and acceptance checks.
Stay inside the phase boundary. Do not start later phases. Do not change
simulator, graph/config, demand, lead-time, reward, cost, KPI, rollout, or seed
semantics unless the assigned phase explicitly requires it and the MDP mapping is
clear.

After implementation, read and follow .cursor/skills/finish-phase/SKILL.md for
this assigned phase. Run the required validation, verify acceptance criteria, and
perform phase bookkeeping allowed by finish-phase. Do not commit, push, create a
PR, merge, stash, rebase, reset, revert files, or start the next phase. The
parent coordinator owns phase checkpoint commits.

You are not alone in the codebase. Preserve user and other-agent changes, and do
not revert edits you did not make.

Return a concise structured report:
- Phase:
- Completion status: COMPLETE / BLOCKED
- Files changed:
- Git status summary:
- Phase-owned files for checkpoint:
- Acceptance evidence:
- Validation commands and results:
- PLAN.md bookkeeping performed:
- Suggested checkpoint commit message:
- Blockers or questions:
```

Add the exact phase status, phase goal, scope bullets, plan-wide required reads,
phase-specific reads, expected write surfaces, implementation order, validation
commands, and acceptance checks from `PLAN.md` below that prompt so the
sub-agent does not need to infer the target from stale context.

## Step 4. After Each Sub-Agent Returns

When the sub-agent reports back:

1. Re-read `PLAN.md`.
2. Run `git status -sb`, `git diff --stat`, and `git diff`.
3. Confirm the assigned phase is complete according to the sub-agent's report,
   `PLAN.md` bookkeeping, and finish-phase acceptance evidence.
4. Confirm the changed files are inside the phase `Expected write surfaces`
   plus generated artifacts/tests that the phase explicitly introduced. If the
   diff reaches unrelated surfaces, stop and ask the user how to proceed.
5. Run a parent verification gate before checkpointing:
   - Always run `uv run python -m pytest --collect-only -q`.
   - Rerun at least one exact command from the phase `Validation commands`.
   - If every exact validation command is too expensive or requires unavailable
     hardware, stop unless the phase itself documents the missing contract and
     the sub-agent marked the phase `blocked`.
6. Apply the Git Discipline checkpoint rules.
7. Record only the structured report summary and checkpoint commit hash, if any,
   in the parent context.

If the phase is `BLOCKED`, validation failed, acceptance evidence is incomplete,
or `PLAN.md` does not reflect the expected phase boundary, stop and ask the user.
Do not launch the next phase.

## Step 5. Continue Phases

If there are more phases after the completed phase, launch a new sub-agent for
the next phase using Step 3. Repeat until every phase from the current phase
through the end of `PLAN.md` is complete.

## Step 6. Final Branch Review And Fix Loop

After every phase in scope is complete and checkpointed, run one final
senior-quality review/fix pass before the final report:

1. Re-read `.cursor/skills/code-review/SKILL.md` and
   `.cursor/skills/code-fix/SKILL.md`.
2. Run `git status -sb`, `git diff --stat <review-base>...HEAD`, and
   `git diff --name-status <review-base>...HEAD`.
3. Run the `code-review` workflow in whole-plan final mode against the current
   branch diff, for example `--whole-plan-final --diff <review-base>`. The
   review must inspect the full current branch diff, identify root causes,
   propose senior-developer-quality fixes, and reject bandaid fixes.
4. If `code-review.md` has actionable HIGH, MEDIUM, or NIT findings, run the
   `code-fix` workflow. The fix pass must repair root causes across the owning
   contract or workflow boundary, preserve simulator and seed semantics, avoid
   bandaids, run targeted validation, and update `code-review.md` statuses.
5. If `code-fix` changed code, rerun at least:
   - `uv run python -m pytest --collect-only -q`
   - `uv run python -m ruff check src/ tests/`
   - one targeted validation command for the changed surface
6. Rerun `code-review` once against the same branch diff after fixes. If new
   actionable findings remain, either run one additional `code-fix` pass when
   the fixes are clearly bounded, or stop and ask the user if the remaining
   issues require broader design or modeling decisions.
7. Apply the same parent-owned git discipline as phase checkpoints. If commits
   are approved, stage only final review/fix files and create a separate commit
   such as `final review: address whole-plan findings`. If commits are disabled,
   record the final review/fix diff stat and validation evidence without
   staging.

Do not push, create PRs, merge, or delete branches during final review unless
the user explicitly requested it.

## Step 7. Finish

When all phases are complete, present a short final report:

- Phases completed.
- Phase checkpoint commits, if created.
- Non-commit checkpoint evidence, if commits were disabled.
- Final code-review result and `code-fix` status counts.
- Final review/fix commit hash, if created.
- Validation highlights per phase.
- Validation highlights from the final review/fix pass.
- Files or surfaces changed at a high level.
- Any residual risks, deferred items, or user decisions still needed.

Do not stage or commit outside the approved phase checkpoint flow unless the
user explicitly asks.
