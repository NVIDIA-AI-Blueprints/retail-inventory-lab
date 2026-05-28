---
name: code-review-and-fix
description: Orchestrate an inventory-lab review-then-fix pass with two sequential sub-agents - the first runs the code-review workflow to produce code-review.md, and only after it completes the second runs the code-fix workflow to implement root-cause fixes. Use when the user invokes /code-review-and-fix or asks to review and then fix the current diff/branch in one delegated pass.
disable-model-invocation: true
---

# Code Review And Fix

Run a two-stage review-then-fix pass without collapsing the boundary between
reviewing and fixing. The parent agent is only the coordinator. Stage 1 spawns
one fresh sub-agent that runs the `code-review` workflow and writes
`code-review.md`. Only after that sub-agent reports completion does Stage 2 spawn
a second fresh sub-agent that runs the `code-fix` workflow against
`code-review.md`.

Reviewing and fixing must never run in the same sub-agent or in parallel.
`code-fix` depends on a completed `code-review.md`, and keeping the reviewer
separate from the fixer preserves an independent audit trail: the reviewer never
edits implementation files, and the fixer is constrained by the recorded
findings.

## Coordinator Rules

- Read `docs/agent_governance.md`, `.cursor/skills/code-review/SKILL.md`,
  `.cursor/skills/code-fix/SKILL.md`, and `PLAN.md` before launching any
  sub-agent. `PLAN.md` is context for both stages, not an execution gate.
- Run the two stages strictly in order. Launch the fix sub-agent only after the
  review sub-agent reports completion and `code-review.md` exists at the
  repository root.
- Use one fresh foreground sub-agent per stage. Prefer the platform's `worker`
  role when available; if the platform names the same role `generalPurpose` or
  `default`, use that equivalent. Never reuse the review sub-agent to fix.
- Forward the user's review scope arguments unchanged to the review sub-agent.
  Accept the same arguments the `code-review` skill accepts: `--paths <glob>`,
  `--diff <ref>`, a bare subdirectory name, or `--whole-plan-final`. If no
  arguments are given, the reviewer uses its full default scope.
- The parent coordinator owns git. Sub-agents may inspect git state but must not
  stage, commit, push, create PRs, merge, stash, rebase, reset, or revert files.
- Do not commit, push, create PRs, or merge unless the user explicitly asks.
  Invoking `/code-review-and-fix` is approval to review and to fix the working
  tree, not to commit or publish.
- If the review sub-agent reports a BLOCKER, or the fix stage hits a governance
  stop condition, a modeling proposal, or a decision not specified in
  `code-review.md`, stop and ask the user how to proceed rather than guessing.

## Git Discipline

Use git only to record state, not to mutate history, unless the user asks.

- Before Stage 1, run `git status -sb`, `git diff --stat`, and
  `git branch --show-current`. Record the review base, preferring
  `git merge-base HEAD origin/main`; if unavailable, record the current `HEAD`.
- If the worktree has unrelated dirty changes, call them out. Do not stash or
  revert without explicit approval. The fixer must preserve those changes.
- Do not branch, stage, or commit as part of this skill. If the user later asks
  to commit the result, stage only the review/fix output files and use a terse
  message such as `review-and-fix: address findings`.

## Step 1. Stage 1 - Code Review Sub-Agent

Launch exactly one fresh foreground sub-agent with this prompt. Substitute the
user's review arguments where indicated:

```text
You are running the inventory-lab code-review workflow only. Do not implement
any fixes.

Read and follow, in order:
1. docs/agent_governance.md
2. .cursor/skills/code-review/SKILL.md
3. PLAN.md as review context only

Apply these review scope arguments verbatim: [INSERT USER ARGS, or "none -> use
the full default code-review scope"].

Produce code-review.md at the repository root exactly as the code-review skill
specifies, including the reproducibility header, severity-ordered findings, root
causes, and suggested fixes. Do not modify any file other than code-review.md.
Do not stage, commit, push, merge, stash, rebase, reset, or revert.

You are not alone in the codebase. Do not revert edits you did not make.

Return a concise structured report:
- Stage: code-review
- Completion status: COMPLETE / BLOCKED
- code-review.md written: yes/no + path
- Severity counts: BLOCKER / HIGH / MEDIUM / NIT
- Review lanes that triggered findings:
- Tooling pass status (ruff, pytest --collect-only):
- Diff base / branch / resolved scope:
- Blockers or questions:
```

## Step 2. After the review sub-agent returns

1. Confirm `code-review.md` exists at the repository root.
2. Run `git status -sb` and confirm the only file changed by this stage is
   `code-review.md`, aside from any pre-existing unrelated dirty files you
   already recorded. If the reviewer touched implementation files, stop and ask.
3. Read the severity counts from both the report and `code-review.md`.
4. Apply the fix gate:
   - If there are no actionable HIGH, MEDIUM, or NIT findings, stop here and
     report that there is nothing to fix. Do not launch the fix sub-agent.
   - If the review reported a BLOCKER that needs a user decision before fixing,
     stop and ask.
   - Otherwise continue to Stage 2.

## Step 3. Stage 2 - Code Fix Sub-Agent

Launch exactly one new fresh foreground sub-agent (never the reviewer) with this
prompt:

```text
You are running the inventory-lab code-fix workflow only. A completed
code-review.md already exists at the repository root.

Read and follow, in order:
1. docs/agent_governance.md
2. .cursor/skills/code-fix/SKILL.md
3. code-review.md
4. PLAN.md as roadmap context only

Implement senior-quality root-cause fixes for the actionable HIGH, MEDIUM, and
NIT findings, run the validation the code-fix skill requires, and update each
finding's Status in code-review.md (FIXED / DEFERRED / PARTIALLY VALIDATED).

Stay within the findings and their owning contracts. Do not change simulator,
graph/config, demand, lead-time, reward, cost, KPI, rollout, or seed semantics
unless a finding explicitly requires it and the MDP mapping is clear; if a
finding is a modeling proposal, mark it DEFERRED rather than implementing it.
Preserve unrelated user changes. Do not stage, commit, push, merge, stash,
rebase, reset, or revert.

Return a concise structured report:
- Stage: code-fix
- Completion status: COMPLETE / BLOCKED
- Findings fixed / deferred / partially validated:
- Files modified:
- Validation commands and results:
- Modeling or roadmap work skipped:
- Risks or follow-up items:
```

## Step 4. After the fix sub-agent returns

1. Re-read `code-review.md` and confirm every actionable finding has a `Status`
   line (FIXED, DEFERRED, or PARTIALLY VALIDATED).
2. Run `git status -sb` and `git diff --stat`. Confirm the changed files
   correspond to the fixed findings plus the `code-review.md` status updates,
   and that the unrelated dirty files recorded before Stage 1 are untouched. If
   the diff reaches unrelated surfaces, stop and ask the user how to proceed.
3. Run a parent verification gate before reporting:
   - `uv run python -m pytest --collect-only -q`
   - at least one targeted validation command for a changed surface, drawn from
     the fix sub-agent's report.
4. If validation fails, the fix introduced unrelated changes, or a finding was
   left inconsistent, stop and ask the user rather than papering over it.

## Step 5. Optional re-review verification

Only when the user explicitly asks for a verified clean pass (for example
`--verify` or "re-review after fixing"), launch one more fresh review sub-agent
against the same diff base to confirm the fixed findings are resolved and no new
actionable findings were introduced. Treat any remaining actionable findings as
a new review-and-fix decision for the user, not an automatic additional fix
loop.

## Step 6. Finish

Present a short final report:

- Review severity counts and the path to `code-review.md`.
- Findings fixed / deferred / partially validated.
- Files modified by the fix stage.
- Parent verification gate results.
- Re-review result, if Step 5 ran.
- Any residual risks, deferred items, or user decisions still needed.

Do not stage, commit, push, or create a PR unless the user explicitly asks.
