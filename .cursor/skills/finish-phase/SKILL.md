---
name: finish-phase
description: Finalize the current inventory-lab phase. Use when the user asks to finish, close out, validate, prepare a PR for, or complete the active phase following the Claude /finish-phase workflow.
---

# Finish Phase

Follow this workflow after implementation. Stop before merging or starting the next phase unless the user explicitly approves.

## Workflow

1. Re-read the phase definition.
   - Read `PLAN.md`, identify the current phase and acceptance criteria verbatim.
   - Read `AGENTS.md` or `CLAUDE.md` Quick Reference and note whether active scenario dimensions need updates after merge.

2. Run the post-edit simulator checklist when simulator or simulator-adjacent code changed.
   - Run `python -m pytest tests/test_transition.py tests/test_invariants.py tests/test_costs.py -v`.
   - Run `python -m pytest -m smoke -v`.
   - Run `python -m pytest -m gpu` when CUDA is available.
   - If Codex sandbox hides GPUs, rerun GPU-sensitive commands with escalated GPU access and state that explicitly.

3. Run the full phase test suite.
   - Run `python -m pytest -v`.
   - Run `python -m ruff check src/ tests/`.
   - Run `python -m mypy src/` when practical.
   - Fix failures before proceeding.

4. Run scaled-network gates when applicable.
   - Run `python -m pytest tests/test_baseline_structure.py` if present.
   - Run `python -m pytest tests/test_ts1_structure.py`.
   - Run `python -m pytest tests/test_ts2_structure.py` if present.

5. Verify acceptance criteria explicitly.
   - Copy each criterion from `PLAN.md`.
   - Mark PASS, FAIL, or DEFERRED with the proving command, output, or file path.
   - Stop if any required criterion is failing.

6. Audit the diff.
   - Run `git status`.
   - Run `git diff --stat`.
   - Run `git log --oneline main..HEAD`.
   - Confirm only current-phase files changed and no unrelated configs/docs drifted.

7. Draft the PR.
   - Title: `Phase <N>: <phase title>`.
   - Body sections: Summary, Files changed, Test plan, Acceptance criteria, Risks/follow-ups, Quick Reference impact.
   - Include MDP elements changed when simulator code changed.
   - Do not push or create a PR unless the user asked for that action.

8. Present the merge plan.
   - Summarize implementation, commands run, acceptance checklist, drafted PR title/body, and exact merge sequence.
   - Use the repo's preferred squash merge flow from `PLAN.md`.

9. Stop.
   - Do not auto-merge.
   - Do not start the next phase.
   - Do not edit `PLAN.md` bookkeeping until the user confirms the phase was merged.

10. Post-merge bookkeeping only after human confirmation.
   - Update `PLAN.md` current-phase marker and prefix the completed phase heading with `[DONE]`.
   - Update `AGENTS.md` / `CLAUDE.md` Quick Reference and test guidance if a phase added scenarios or gates.
   - Commit bookkeeping directly on `main` with the phase marker commit message.
