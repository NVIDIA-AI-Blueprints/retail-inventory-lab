---
name: code-fix
description: Implement HIGH and MEDIUM findings from inventory-lab code-review.md. Use when the user asks to fix review findings, run /code-fix parity, or address a generated code review audit.
---

# Code Fix

Read `code-review.md` and implement all HIGH and MEDIUM fixes. Do not commit changes unless explicitly asked.

## Workflow

1. Load context.
   - Read `AGENTS.md` or `CLAUDE.md`.
   - Read `PLAN.md`.
   - Read `docs/math_appendix.md`.
   - Read `docs/simulator_tests.md`.
   - If graph/compiler/config/scenario findings exist, also read `docs/config_schema.md`, `docs/data_contract.md`, and `configs/networks/COMPILED_GRAPH_SPEC.md`.

2. Read review findings.
   - Read root `code-review.md`.
   - If missing, stop and tell the user to run code review first.
   - Parse HIGH and MEDIUM findings.
   - If none exist, stop and say no HIGH or MEDIUM issues need fixing.

3. Plan fixes before editing.
   - For `src/inventory_lab/sim/` or `src/inventory_lab/graph/`: restate affected simulator contract, MDP element(s), tensor shapes, device placement, and smallest safe change.
   - For `envs/`, `training/`, or `policies/`: confirm wrappers remain thin and no CPU-heavy hot-path logic is introduced.
   - For dead code or abstraction cleanup: confirm no other module depends on removed code.
   - For tests/docs/automation: confirm coverage or validation improves without changing simulator semantics.

4. Implement fixes.
   - Fix HIGH findings first, then MEDIUM findings.
   - Make the smallest change that resolves each finding.
   - Avoid unrelated refactors.

5. Validate in layers.
   - Run targeted tests for each fix.
   - Always run `python -m ruff check src/ tests/`.
   - For simulator/graph fixes, run relevant unit/invariant tests and scaled-network gates.
   - For rollout, training, GPU hot path, actions, observations, costs, or baseline policies, run seeded smoke coverage and GPU checks when relevant.
   - If Codex sandbox hides GPUs, rerun GPU-sensitive validation with escalated GPU access and report that explicitly.
   - After targeted checks, run `python -m pytest -v` when practical.

6. Update `code-review.md`.
   - For each fixed finding append:

```
- **Status:** FIXED — <brief description>
```

   - For deferred findings append:

```
- **Status:** DEFERRED — <reason>
```

7. Present results.
   - Number fixed vs deferred.
   - Files modified.
   - Test results.
   - Risks or follow-ups.

Do not delete `code-review.md`; it is the audit trail.
