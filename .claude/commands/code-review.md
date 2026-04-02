Review the codebase for correctness, GPU compliance, and unnecessary bloat. Follow each step exactly.

If `$ARGUMENTS` is provided, scope the review to `src/inventory_lab/$ARGUMENTS/` and its corresponding tests in `tests/`. If `$ARGUMENTS` is empty, review the full `src/` and `tests/` trees.

---

## Step 1: Load context

1. Read `CLAUDE.md` to load governing rules.
2. Read `PLAN.md` to understand the current phase and project state.
3. Read `docs/math_appendix.md` for the formal simulator contract (state variables, 10-step transition order, cost decomposition, tensor shapes).

---

## Step 2: Review — Priority 1 — Simulator is source of truth / MDP formulation

This is the highest-priority review axis. Every violation here is a HIGH finding.

- Verify the transition kernel (`src/inventory_lab/sim/transition.py`) follows the 10-step order defined in `docs/math_appendix.md` section A.5. Any reordering or omission is HIGH.
- Verify state variables in `src/inventory_lab/sim/state.py` match the shapes and semantics in A.2 / A.9.
- Verify cost decomposition in `src/inventory_lab/sim/costs.py` matches the 5 named components in A.6.
- Verify proportional rationing in `src/inventory_lab/sim/rationing.py` guarantees inventory nonnegativity (T6a).
- Verify wrappers (`src/inventory_lab/envs/`, `src/inventory_lab/training/`) do **not** redefine transition, reward, or stochastic-process semantics. They must consume simulator outputs, not duplicate them.
- Verify actions (`src/inventory_lab/envs/actions.py`) and observations (`src/inventory_lab/envs/observations.py`) are derived from simulator state, not independently computed.
- Verify that every simulator component maps to one of the five MDP elements: state variables, decision variables, exogenous information, transition function, objective function.

---

## Step 3: Review — Priority 2 — GPU-native architecture

Violations here are HIGH if in the hot simulation path, MEDIUM otherwise.

- Search for `.cpu()`, `.numpy()`, `.item()`, and `.tolist()` calls in the hot path: `src/inventory_lab/sim/`, `src/inventory_lab/envs/`, `src/inventory_lab/training/`. Any occurrence during rollout generation is HIGH.
- Search for Python `for` loops that iterate over environments or time steps in the hot path. Vectorized torch operations must replace per-environment loops.
- Check for repeated `torch.tensor()` construction from Python scalars inside step/rollout functions (should be pre-allocated).
- Verify that state tensors, observations, and cost computation remain on GPU throughout rollout. Look for unnecessary host-device transfers.
- Check `src/inventory_lab/sim/rollout.py` for any CPU-side logic that should be batched on GPU.

---

## Step 4: Review — Priority 3 — Unnecessary abstraction and bloat

Violations here are typically MEDIUM.

- Look for overly deep inheritance hierarchies or excessive ABC/Protocol usage that adds indirection without value.
- Look for wrapper layers that duplicate logic already present in the simulator core.
- Look for dead code: unused functions, unreachable branches, commented-out blocks.
- Run `ruff check src/ tests/` and note any unused imports or style violations.
- Check for config fields (in `src/inventory_lab/config/`) that are declared but never consumed by any runtime code.
- Check if any single module has grown beyond its documented scope (e.g., a wrapper owning transition logic).

---

## Step 5: Write findings

Create a file `code-review.md` at the repository root with the following structure:

```
# Code Review — <today's date>

## Scope
<which modules/directories were reviewed>

## Summary
<1-2 paragraph executive summary of overall health and key risks>

## Findings

### HIGH — <short title>
- **Files:** <file paths>
- **Evidence:** <specific code references with line numbers>
- **Risk:** <what goes wrong if this is not fixed>
- **Suggested fix:** <concrete, actionable change>

### MEDIUM — <short title>
- **Files:** <file paths>
- **Evidence:** <specific code references with line numbers>
- **Risk:** <what goes wrong if this is not fixed>
- **Suggested fix:** <concrete, actionable change>

## Clean areas
<list modules/areas that passed all checks with no issues>
```

Rules for the findings file:
- Order findings by priority: all HIGH before all MEDIUM.
- Each finding must reference specific files and line numbers as evidence.
- Each suggested fix must be concrete enough to implement without further research.
- If no issues are found, state that explicitly under "Clean areas" and omit the Findings section.

---

## Step 6: Present results

Print a summary to the user:
- Number of HIGH and MEDIUM findings
- Which review priorities triggered findings
- Location of the output file (`code-review.md`)

Do not implement any fixes. The `/code-fix` command handles that.
