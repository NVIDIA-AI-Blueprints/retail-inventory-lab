Finalize the current phase. Follow each step in order. STOP after step 9 and wait for explicit human approval before merging or starting the next phase (CLAUDE.md §Phase Boundary Rule).

## 1. Re-read the phase definition

- Read `PLAN.md` and identify the current phase, its sub-phase letter (if any), and its acceptance criteria verbatim.
- Read `CLAUDE.md` §Quick Reference to confirm whether the phase introduces a new active scenario (e.g. M6 adds `test_structure_2`); if it does, the Quick Reference block in `CLAUDE.md` will need to be updated in step 8.

## 2. Run the post-edit checklist if simulator code changed

If any file under `src/inventory_lab/sim/`, `src/inventory_lab/envs/`, or simulator-adjacent kernels changed in this branch, complete the post-edit checklist from `CLAUDE.md` §Change Management Rules:

```
python -m pytest tests/test_transition.py tests/test_invariants.py tests/test_costs.py -v
python -m pytest -m smoke -v                        # batched GPU rollout + baseline
python -m pytest -m gpu                             # only if CUDA is available
```

Report changed files, commands run, risks, and unresolved assumptions. A green learning curve is not proof of correctness — invariants and baseline comparisons are.

## 3. Run the full test suite for the phase

```
python -m pytest -v                                 # everything (GPU auto-skips without CUDA)
python -m ruff check src/ tests/
python -m mypy src/                                 # recommended; not currently in CLAUDE.md §Environment Verification
```

If any tests fail, fix them and re-run. Do not proceed to step 4 with a red suite.

## 4. Run the scaled-network gate (if applicable)

Per `CLAUDE.md` §Validation Rules, when graph compilation, topology CSVs, or scenario wiring changed, run:

```
python -m pytest tests/test_baseline_structure.py
python -m pytest tests/test_ts1_structure.py
python -m pytest tests/test_ts2_structure.py        # only if it exists (M6+)
```

All scaled-network scenarios that exist on `main` must still pass — even if the current phase only touched one scenario.

## 5. Verify acceptance criteria explicitly

Reproduce the acceptance-criteria list from `PLAN.md` for this phase as a checklist, and mark each item PASS / FAIL with the command, output, or file path that proves it. Do not summarize — quote the criterion verbatim so the human reviewer can audit.

If any criterion is FAIL or DEFERRED, stop and report. Do not draft a PR for an incomplete phase.

## 6. Audit the diff

```
git status
git diff --stat
git log --oneline main..HEAD
```

Confirm:
- Only files relevant to the current phase changed (CLAUDE.md §General workflow: "Only change files required for the current phase").
- No accidental changes to unrelated configs, scenarios, or docs.
- Commit messages follow `phase-<N>: <what changed>` (PLAN.md §Commits).

If any new shell command appeared in the phase that is not covered by `.claude/settings.json`, update the allowlist and call it out in the PR body.

## 7. Draft the PR

**PR title:** `Phase <N>: <phase title>` (matches `PLAN.md` §Pull requests)

**PR body sections (use a heredoc when invoking `gh pr create`):**

- **Summary** — what was implemented; why; which MDP element(s) changed if simulator code was touched.
- **Files changed** — grouped by area (config / graph / sim / tests / docs).
- **Test plan** — every command run in steps 2–4 with PASS/FAIL.
- **Acceptance criteria** — the verbatim checklist from step 5.
- **Risks / follow-ups** — known limitations, deferred work, and items added to `future-work.md`.
- **Quick Reference impact** — list any updates needed to `CLAUDE.md` §Quick Reference (active scenarios, dimensions).

Push the branch and open the PR for review:

```
git push -u origin <branch>
gh pr create --title "Phase <N>: <phase title>" --body "$(cat <<'EOF'
... body sections above ...
EOF
)"
```

## 8. Present the merge plan to the human

Print:

- Everything implemented in this phase.
- Every command run with its result (steps 2–4).
- The acceptance-criteria checklist from step 5.
- The drafted PR title and body.
- The exact merge sequence the human will run (PLAN.md §Merge process: rebase onto latest `main`, prefer squash):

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

## 9. STOP

Per `CLAUDE.md` §Phase Boundary Rule: do not auto-merge, do not auto-start the next phase, do not edit `PLAN.md` yet. Wait for explicit human approval.

## 10. Post-merge bookkeeping (only after the human confirms the merge landed on `main`)

- Update `PLAN.md`: change the **Current Phase** marker to the next phase, and prefix the just-merged phase heading with `[DONE]`.
- If the phase introduced a new active scenario, update `CLAUDE.md` §Quick Reference §"Active scenarios" with the new scenario's dimensions.
- If the phase introduced a new scaled-network test file, update `CLAUDE.md` §Validation Rules §"Scaled-network gate" and `CLAUDE.md` §Test Execution to mention it.
- Commit those bookkeeping edits directly on `main` with message `phase-<N>: mark done and advance current-phase marker`.
