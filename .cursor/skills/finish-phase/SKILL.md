---
name: finish-phase
description: Finalize the current inventory-lab phase. Use when the user asks to finish, close out, validate, prepare a PR for, or complete the active phase following the Claude /finish-phase workflow.
---

# Finish Phase

Follow this workflow after implementation. Stop before merging or starting the
next phase unless the user explicitly approves.

## 1. Re-read the phase definition

- Read `docs/agent_governance.md`.
- Read `PLAN.md` and identify the current phase, its sub-phase letter if any,
  and its acceptance criteria verbatim.
- Confirm whether the phase introduces a new active scenario or validation gate.
  If it does, the Quick Reference and test guidance in
  `docs/agent_governance.md` will need to be updated during post-merge
  bookkeeping.

## 2. Run focused diagnostics if simulator code changed

If any file under `src/inventory_lab/sim/`, `src/inventory_lab/envs/`, or
simulator-adjacent kernels changed in this branch, run the smallest focused
diagnostics that can fail fast before the full closeout:

```
uv run python -m pytest tests/test_transition.py tests/test_invariants.py tests/test_costs.py -v
```

Use `uv run python -m pytest -m smoke -v` or `uv run python -m pytest -m gpu`
only when a targeted smoke/GPU diagnostic will materially shorten debugging. If
the full suite in step 3 will run with the required hardware visible, do not
rerun those marker subsets afterward.

Report changed files, commands run, risks, and unresolved assumptions. A green
learning curve is not proof of correctness; invariants and baseline comparisons
are.

If a sandbox hides GPUs, rerun GPU-sensitive commands with escalated GPU access
when available and state that explicitly.

## 3. Run the authoritative closeout gate

```
uv run python -m pytest -v
uv run python -m ruff check src/ tests/
uv run python -m mypy src/                                 # recommended when practical
```

If any tests fail, fix them and rerun. Do not proceed with a red suite unless
the failure is clearly pre-existing and reported as a blocker or validation gap.
When this full-suite run succeeds with the required GPU visibility, it subsumes
separate smoke, GPU, and explicit scaled-network reruns.

## 4. Run the scaled-network gate if applicable

Per `docs/agent_governance.md` Validation Rules, when graph compilation,
topology CSVs, or scenario wiring changed, cover all maintained scaled-network
scenarios. If step 3 passed, cite that full-suite result; otherwise run the
explicit paths once:

```
uv run python -m pytest tests/test_baseline_structure.py   # if present
uv run python -m pytest tests/test_ts1_structure.py tests/test_ts2_structure.py
```

All scaled-network scenarios that exist on `main` must still pass, even if the
current phase only touched one scenario. Do not run this block again after a
successful full suite unless you need an explicit PR proof line.

## 5. Verify acceptance criteria explicitly

Reproduce the acceptance-criteria list from `PLAN.md` for this phase as a
checklist, and mark each item PASS / FAIL / DEFERRED with the command, output,
or file path that proves it. Quote each criterion verbatim so the reviewer can
audit it.

If any required criterion is FAIL or DEFERRED, stop and report. Do not draft a
PR for an incomplete phase.

## 6. Audit the diff

```
git status
git diff --stat
git log --oneline main..HEAD
```

Confirm:

- Only files relevant to the current phase changed.
- No accidental changes to unrelated configs, scenarios, or docs.
- Commit messages follow `phase-<N>: <what changed>` from `PLAN.md`.

If any new shell command appeared in the phase that is not covered by
`.claude/settings.json`, update the allowlist and call it out in the PR body.

## 7. Draft the PR

**PR title:** `Phase <N>: <phase title>` matching `PLAN.md` Pull requests.

**PR body sections:**

- **Summary** - what was implemented; why; which MDP element(s) changed if
  simulator code was touched.
- **Files changed** - grouped by area: config, graph, sim, tests, docs.
- **Test plan** - every command run in steps 2-4 with PASS/FAIL.
- **Acceptance criteria** - the verbatim checklist from step 5.
- **Risks / follow-ups** - known limitations, deferred work, and items added to
  `docs/future-work.md`.
- **Quick Reference impact** - list any updates needed to
  `docs/agent_governance.md` Quick Reference.

Do not push or create a PR unless the user explicitly asked for that action.

## 8. Present the merge plan to the human

Print:

- Everything implemented in this phase.
- Every command run with its result.
- The acceptance-criteria checklist from step 5.
- The drafted PR title and body.
- The exact merge sequence the human will run, following `PLAN.md` Merge process:

```
git fetch origin
git checkout phase-<N><letter?>-<short-name>
git rebase origin/main
git checkout main
git pull --ff-only origin main
git merge --squash phase-<N><letter?>-<short-name>
git commit -m "Phase <N>: <phase title>"
git push origin main
git branch -d phase-<N><letter?>-<short-name>
git push origin --delete phase-<N><letter?>-<short-name>
```

## 9. Stop

Per `docs/agent_governance.md` Phase Boundary Rule: do not auto-merge, do not
auto-start the next phase, and do not edit `PLAN.md` bookkeeping yet. Wait for
explicit human approval.

## 10. Post-merge bookkeeping

Only after the human confirms the merge landed on `main`:

- Update `PLAN.md`: change the Current Phase marker to the next phase, and
  prefix the just-merged phase heading with `[DONE]`.
- If the phase introduced a new active scenario, update
  `docs/agent_governance.md` Quick Reference with the new dimensions.
- If the phase introduced a new scaled-network test file, update
  `docs/agent_governance.md` Validation Rules and Test Execution guidance.
- Commit bookkeeping directly on `main` with message
  `phase-<N>: mark done and advance current-phase marker`.
