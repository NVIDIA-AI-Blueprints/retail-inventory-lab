Read code-review.md and implement all HIGH and MEDIUM fixes. Follow each step exactly.

---

## Step 1: Load context

1. Read `CLAUDE.md` to load governing rules, especially the "Change Management Rules for Claude" and "What Must Always Be True" sections.
2. Read `PLAN.md` to understand the current phase and project state.
3. Read `docs/math_appendix.md` for the formal simulator contract.

---

## Step 2: Read review findings

1. Read `code-review.md` from the repository root.
2. If `code-review.md` does not exist, stop immediately and tell the user: "No code-review.md found. Run `/code-review` first to generate findings."
3. Parse all HIGH and MEDIUM findings. If there are no findings, stop and tell the user: "No issues to fix. code-review.md has no HIGH or MEDIUM findings."

---

## Step 3: Plan fixes

For each finding, before editing any code:

1. If the fix touches core simulator code (`src/inventory_lab/sim/`, `src/inventory_lab/graph/`):
   - Restate the affected simulator contract section.
   - State which MDP element(s) change: state variables, decision variables, exogenous information, transition function, or objective function.
   - Identify affected tensor shapes and device placement.
   - Propose the smallest safe change.

2. If the fix touches wrapper/integration code (`src/inventory_lab/envs/`, `src/inventory_lab/training/`, `src/inventory_lab/policies/`):
   - Confirm the wrapper is not becoming the source of truth.
   - Confirm the change does not introduce CPU-heavy logic in the hot path.

3. If the fix is removing dead code or unnecessary abstraction:
   - Confirm no other module depends on the code being removed.

---

## Step 4: Implement fixes

Implement all HIGH findings first, then all MEDIUM findings. For each fix:

1. Make the smallest change that resolves the finding.
2. Do not refactor beyond what the finding requires.
3. Do not introduce new abstractions unless the finding explicitly calls for one.

---

## Step 5: Run tests

Run the full test and lint suite:
```
python -m pytest -v
python -m ruff check src/ tests/
```

If any test fails:
1. Diagnose whether the failure is caused by the fix or was pre-existing.
2. If caused by the fix, correct the fix and re-run.
3. If pre-existing, note it but do not block on it.

---

## Step 6: Update code-review.md

Update `code-review.md` in place. For each finding that was addressed, append a status line:

```
- **Status:** FIXED — <brief description of what changed>
```

For any finding that could not be safely fixed, append:

```
- **Status:** DEFERRED — <reason why the fix was not applied>
```

---

## Step 7: Present results

Print a summary to the user:
- Number of findings fixed vs. deferred
- Files modified
- Test results (pass/fail counts)
- Any risks or follow-up items

**Do not commit changes.** The user decides when to commit.

Delete the code-review.md file before the commit.