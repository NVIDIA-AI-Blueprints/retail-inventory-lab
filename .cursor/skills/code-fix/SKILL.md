---
name: code-fix
description: Implement HIGH and MEDIUM findings from inventory-lab code-review.md. Use when the user asks to fix review findings, run /code-fix parity, or address a generated code review audit.
---

# Code Fix

Read `code-review.md` and implement all HIGH and MEDIUM fixes. Do not commit
changes unless explicitly asked. This workflow is the authoritative body for the
Claude `/code-fix` command.

## Step 1. Load context

1. Read `docs/agent_governance.md`.
2. Read `PLAN.md` to understand the current phase and project state.
3. Read `docs/math_appendix.md` for the formal simulator contract.
4. Read `docs/simulator_tests.md` for the required validation layers.
5. If any finding touches graph/compiler/config/scenario-scaling work, also read:
   - `docs/config_schema.md`
   - `docs/data_contract.md`
   - `configs/networks/COMPILED_GRAPH_SPEC.md`
6. Use `PLAN.md`, the scoped configs, and the affected tests as the source of
   truth for scenario dimensions. Do not assume baseline dimensions apply to
   scaled-network findings.

## Step 2. Read review findings

1. Read `code-review.md` from the repository root.
2. If `code-review.md` does not exist, stop immediately and tell the user:
   "No code-review.md found. Run `/code-review` first to generate findings."
3. Parse all HIGH and MEDIUM findings.
4. If there are no findings, stop and tell the user: "No issues to fix.
   code-review.md has no HIGH or MEDIUM findings."

## Step 3. Plan fixes before editing

For each finding:

1. If the fix touches core simulator code (`src/inventory_lab/sim/`,
   `src/inventory_lab/graph/`):
   - Restate the affected simulator contract section.
   - State which MDP element(s) change: state variables, decision variables,
     exogenous information, transition function, or objective function.
   - Identify affected tensor shapes and device placement.
   - Propose the smallest safe change.
2. If the fix touches wrapper/integration code (`src/inventory_lab/envs/`,
   `src/inventory_lab/training/`, `src/inventory_lab/policies/`):
   - Confirm the wrapper is not becoming the source of truth.
   - Confirm the change does not introduce CPU-heavy logic in the hot path.
3. If the fix is removing dead code or unnecessary abstraction:
   - Confirm no other module depends on the code being removed.
4. If the fix touches tests, command docs, or review automation for scaled
   scenarios:
   - Confirm the change improves automated coverage or validation for the
     intended topology without changing simulator semantics.
   - Confirm marker or command guidance matches real tests in `tests/` and
     `pyproject.toml`.

## Step 4. Implement fixes

Implement all HIGH findings first, then all MEDIUM findings. For each fix:

1. Make the smallest change that resolves the finding.
2. Do not refactor beyond what the finding requires.
3. Do not introduce new abstractions unless the finding explicitly calls for one.

## Step 5. Run tests

Run validation in layers, from most targeted to broadest:

1. Run the smallest targeted tests that exercise each fixed finding.
2. If a fix touches core simulator or graph/compiler code, also run the relevant
   validation expected by `docs/agent_governance.md` and
   `docs/simulator_tests.md`:
   - affected unit tests
   - at least one property or invariant test if transition, mask, or
     conservation semantics changed
   - `uv run python -m pytest tests/test_ts1_structure.py tests/test_ts2_structure.py`
     when scaled topology, graph compilation, or scenario wiring is touched and
     the full suite will not be run
3. If a fix touches rollout, hot-path GPU code, envs, training integration,
   actions, observations, costs, or baseline policies, also run:
   - at least one seeded deterministic smoke test if available
   - at least one batched GPU rollout or smoke check if CUDA is available;
     otherwise report the gap explicitly
   - at least one baseline sanity or KPI-oriented test when cost or policy
     behavior changed
4. After targeted checks, run one broad regression gate when practical:

```
uv run python -m pytest -v
uv run python -m ruff check src/ tests/
```

Do not run an earlier standalone `ruff check` unless lint is the finding being
fixed or you want a fail-fast diagnostic. A successful full-suite run covers
smoke, GPU-marked, and explicit scaled-network tests in the same environment; if
you skip full pytest, run the relevant explicit paths once.

If any test fails:

1. Diagnose whether the failure is caused by the fix or was pre-existing.
2. If caused by the fix, correct the fix and rerun.
3. If the failure appears pre-existing, document the exact failing command/test
   and whether it blocks confidence in the fix.
4. Fix pre-existing failures only when clearly in scope and low risk; otherwise
   mark the related finding as deferred or partially validated.

If a sandbox hides GPUs, rerun GPU-sensitive validation with escalated GPU access
when available and report that explicitly.

## Step 6. Update `code-review.md`

Update `code-review.md` in place. For each addressed finding, append:

```
- **Status:** FIXED - <brief description of what changed>
```

For any finding that could not be safely fixed, append:

```
- **Status:** DEFERRED - <reason why the fix was not applied>
```

Do not delete `code-review.md`; it is the audit trail for what was fixed,
deferred, and how validation turned out.

## Step 7. Present results

Print a summary to the user:

- Number of findings fixed vs deferred
- Files modified
- Test results
- Any risks or follow-up items

Do not commit changes unless the user explicitly asks.
