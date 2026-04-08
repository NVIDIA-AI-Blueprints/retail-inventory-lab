Review the codebase for correctness, GPU compliance, test adequacy, and unnecessary bloat. Follow each step exactly.

If `$ARGUMENTS` is provided, scope the review to the matching area under `src/inventory_lab/$ARGUMENTS/`, the corresponding tests in `tests/`, and any directly related config or docs files. If the scope touches graph compilation, network topology, config wiring, or scaled scenarios, include the relevant files under `configs/`, plus `docs/config_schema.md`, `docs/data_contract.md`, and `configs/networks/COMPILED_GRAPH_SPEC.md`. If `$ARGUMENTS` is empty, review the full `src/` and `tests/` trees plus any phase-relevant configs under `configs/`.

---

## Step 1: Load context

1. Read `CLAUDE.md` to load governing rules.
2. Read `PLAN.md` to understand the current phase and project state.
3. Read `docs/math_appendix.md` for the formal simulator contract (state variables, 10-step transition order, cost decomposition, tensor shapes).
4. Read `docs/simulator_tests.md` for the required validation layers and milestone test expectations.
5. If the review touches graph/compiler/config/scaling work, also read:
   - `docs/config_schema.md`
   - `docs/data_contract.md`
   - `configs/networks/COMPILED_GRAPH_SPEC.md`
6. Use `PLAN.md` and the scoped configs/tests as the source of truth for scenario dimensions and active topology. Do not assume the baseline scenario dimensions in `CLAUDE.md` apply to every review scope.

---

## Step 2: Review — Priority 0 — Scenario and graph/config correctness

Violations here are HIGH when they can mis-wire topology, action space, or scenario semantics; otherwise MEDIUM.

- If the scope touches `src/inventory_lab/graph/`, `configs/networks/`, or scenario-specific configs/tests, verify that compiled graph data, masks, and dimensions match the intended topology and scenario.
- Check node-type handling, supplier/retailer masks, and any scenario-specific node classes (for example DCs) for downstream correctness.
- Verify edge topology, SKU eligibility, and effective action-space size `|F|` are defined by config/compiled graph data rather than hardcoded assumptions.
- Ensure scaled-scenario coverage exists when topology or graph compilation changes. Review `tests/test_ts1_structure.py` or the equivalent scenario test for the affected network.
- Flag any command/docs/test guidance that would cause automated review or smoke coverage to miss the scaled scenario being changed.

---

## Step 3: Review — Priority 1 — Simulator is source of truth / MDP formulation

This is the highest-priority simulator axis. Every violation here is a HIGH finding.

- Verify the transition kernel (`src/inventory_lab/sim/transition.py`) follows the 10-step order defined in `docs/math_appendix.md` section A.5. Any reordering or omission is HIGH.
- Verify state variables in `src/inventory_lab/sim/state.py` match the shapes and semantics in A.2 / A.9.
- Verify cost decomposition in `src/inventory_lab/sim/costs.py` matches the 5 named components in A.6.
- Verify proportional rationing in `src/inventory_lab/sim/rationing.py` guarantees inventory nonnegativity (T6a).
- Verify graph compilation and simulator wiring keep topology, masks, and action semantics in the simulator/config layer rather than duplicating them in wrappers or tests.
- Verify wrappers (`src/inventory_lab/envs/`, `src/inventory_lab/training/`) do **not** redefine transition, reward, or stochastic-process semantics. They must consume simulator outputs, not duplicate them.
- Verify actions (`src/inventory_lab/envs/actions.py`) and observations (`src/inventory_lab/envs/observations.py`) are derived from simulator state, not independently computed.
- Verify that every simulator component maps to one of the five MDP elements: state variables, decision variables, exogenous information, transition function, objective function.

---

## Step 4: Review — Priority 2 — GPU-native architecture

Violations here are HIGH if in the hot simulation path, MEDIUM otherwise.

- Search for `.cpu()`, `.numpy()`, `.item()`, and `.tolist()` calls in the hot path: `src/inventory_lab/sim/`, `src/inventory_lab/envs/`, `src/inventory_lab/training/`. Any occurrence during rollout generation is HIGH.
- Search for Python `for` loops that iterate over environments or time steps in the hot path. Vectorized torch operations must replace per-environment loops.
- Check for repeated `torch.tensor()` construction from Python scalars inside step/rollout functions (should be pre-allocated).
- Verify that state tensors, observations, and cost computation remain on GPU throughout rollout. Look for unnecessary host-device transfers.
- Check `src/inventory_lab/sim/rollout.py` for any CPU-side logic that should be batched on GPU.
- For scaled scenarios, check whether larger `N`, `E`, `K`, or `|F|` introduce CPU-heavy bookkeeping, Python-side shape logic, or per-edge/per-SKU loops that would not be visible on the baseline graph.

---

## Step 5: Review — Priority 3 — GPU performance maximization (single-GPU)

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
- Check whether scaled-network tests and configs exercise large-enough graph/action dimensions to expose rollout or memory regressions on a single GPU.
- Do **not** flag absence of multi-GPU, `DistributedDataParallel`, or multi-node support. These are planned for a future phase.

---

## Step 6: Review — Priority 4 — Test coverage and automation readiness

Violations here are MEDIUM unless they hide a correctness or architecture regression, in which case they are HIGH.

- Verify the affected behavior is covered by the right test layers from `docs/simulator_tests.md`: unit, property, smoke, regression, and performance where relevant.
- For graph/topology/scaling changes, ensure both baseline and scaled-scenario coverage are considered where relevant (`tests/test_graph_compiler.py`, `tests/test_ts1_structure.py`, rollout/invariant tests, and any scenario-specific fixtures).
- Check that test markers and documented commands actually select the intended coverage. Flag mismatches where `pytest -m smoke` or similar guidance would miss important scaled-network tests.
- Flag missing seeded deterministic smoke, batched GPU rollout, baseline sanity, or throughput-sensitive checks when the touched code path requires them.

---

## Step 7: Review — Priority 5 — Unnecessary abstraction and bloat

Violations here are typically MEDIUM.

- Look for overly deep inheritance hierarchies or excessive ABC/Protocol usage that adds indirection without value.
- Look for wrapper layers that duplicate logic already present in the simulator core.
- Look for dead code: unused functions, unreachable branches, commented-out blocks.
- Run `ruff check src/ tests/` and note any unused imports or style violations.
- Check for config fields (in `src/inventory_lab/config/`) that are declared but never consumed by any runtime code.
- Check if any single module has grown beyond its documented scope (e.g., a wrapper owning transition logic).

---

## Step 8: Write findings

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
- Note when a finding is specific to scaled-topology review coverage, config wiring, or test-command drift so `/code-fix` can validate the right scenario afterward.
- If no issues are found, state that explicitly under "Clean areas" and omit the Findings section.

---

## Step 9: Present results

Print a summary to the user:
- Number of HIGH and MEDIUM findings
- Which review priorities triggered findings
- Whether scaled-network or config/topology checks were included
- Location of the output file (`code-review.md`)

Do not implement any fixes. The `/code-fix` command handles that.
