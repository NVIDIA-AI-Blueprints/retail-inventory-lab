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

## Step 4: Review — Priority 3 — GPU performance maximization (single-GPU)

This priority goes beyond correctness (Priority 2) and asks whether the code fully exploits single-GPU parallelism and throughput. Multi-GPU / distributed execution is out of scope for now and will be implemented later; do not flag the absence of multi-GPU support. Violations here are MEDIUM unless they cause order-of-magnitude slowdowns, which are HIGH.

- Check for opportunities to fuse sequential element-wise operations into single kernels (e.g., chained `torch.clamp` / `torch.where` / arithmetic that could be combined with `torch.compile` or custom fused ops).
- Look for redundant tensor allocations inside the step loop that could be pre-allocated once and rewritten in-place (e.g., `torch.zeros_like()` called every step for temporaries).
- Check whether batch dimensions are large enough to saturate GPU SMs on a single device. Flag any hardcoded small batch sizes or missing guidance on scaling batch size to hardware.
- Look for sequential Python-level loops over time steps in rollout functions that could be replaced with batched multi-step kernels or at minimum decorated with `torch.compile`.
- Check whether `torch.no_grad()` is used during inference/evaluation rollouts to avoid unnecessary autograd overhead.
- Look for repeated indexing operations (e.g., `tensor[mask]` followed by scatter back) that could be replaced with in-place masked operations (`tensor.masked_fill_`, `torch.where`).
- Check for unnecessary synchronization points: `torch.cuda.synchronize()`, `.item()`, `print(tensor)`, or implicit syncs from shape-dependent control flow on GPU tensors.
- Look for memory layout inefficiencies: non-contiguous tensors being passed to operations that benefit from contiguity, or missing `.contiguous()` before performance-critical kernels.
- Check whether mixed precision (`torch.float16` / `torch.bfloat16`) is used or could be used for forward passes and rollout generation where full float32 precision is unnecessary.
- Look for CPU-bound bottlenecks between GPU steps: Python logging, metric formatting, or dictionary construction that could be deferred to end-of-rollout.
- Do **not** flag absence of multi-GPU, `DistributedDataParallel`, or multi-node support. These are planned for a future phase.

---

## Step 5: Review — Priority 4 — Unnecessary abstraction and bloat

Violations here are typically MEDIUM.

- Look for overly deep inheritance hierarchies or excessive ABC/Protocol usage that adds indirection without value.
- Look for wrapper layers that duplicate logic already present in the simulator core.
- Look for dead code: unused functions, unreachable branches, commented-out blocks.
- Run `ruff check src/ tests/` and note any unused imports or style violations.
- Check for config fields (in `src/inventory_lab/config/`) that are declared but never consumed by any runtime code.
- Check if any single module has grown beyond its documented scope (e.g., a wrapper owning transition logic).

---

## Step 6: Write findings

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

## Step 7: Present results

Print a summary to the user:
- Number of HIGH and MEDIUM findings
- Which review priorities triggered findings
- Location of the output file (`code-review.md`)

Do not implement any fixes. The `/code-fix` command handles that.
