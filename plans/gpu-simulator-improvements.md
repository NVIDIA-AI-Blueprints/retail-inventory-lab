# GPU Simulator Execution and Memory Improvements

## Execution State

**Current Phase:** Phase 2 - Profile and Reduce Execution Overhead
**Status:** pending
**Next Phase:** Phase 3 - Reduce Pipeline Memory Traffic
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path
**Integration Target:** codex/gpu-simulator-improvement-plan

Implementation resumed with explicit user direction on September 11, 2026.
Phase 1 passed frozen-source validation and independent review. Measurements below describe the reviewed baseline, not
validation of future changes.

## Goal and Scope

Improve GPU simulator throughput and the size of workloads that fit in GPU
memory, in this priority order:

1. Remove confirmed rollout synchronization, then reduce measured execution
   overhead.
2. Reduce pipeline memory traffic and bound GPU trajectory storage.

Randomness changes are being addressed separately and are excluded from this
plan. Preserve the randomness contract present at implementation time, including
draw ordering, episode identity, stream separation, and replay guarantees. This run uses its immutable source commit; do not rebase or consume another
run's partial work. At later authorized integration, reconcile the separately
completed randomness changes and validate the combined revision.

Keep simulator truth in `inventory-lab/src/sim/` and immutable scenario bundles.
Adapters and evaluation code may consume simulator APIs but must not duplicate
transition semantics. Assistant behavior, new inventory models, distributed
trajectory support, and unrelated test cleanup are out of scope.

## Relationship to Existing Work

`plans/simulator-review-repairs.md` already tracks the Boolean-indexing issue as
R002 and addresses it in Phase 3. Inspect that work before implementing Phase 1
here. Reuse the repair if it has landed and run this plan's validation against
it; do not implement a second solution or mark this phase complete solely from
the other plan's status. Its GPU test-infrastructure repairs may also be needed
before broader validation. Record dependencies and any unrelated baseline
failures explicitly.

## Baseline Evidence

Measured on September 10, 2026, at source commit
`f92577bf22c1d84925cb00e41cc165bfde690252`, outside the filesystem sandbox:

- Python 3.12.3; PyTorch 2.13.0+cu130; CUDA runtime 13.0.
- PyTorch device `cuda:0`: NVIDIA GB300. A separate RTX 4000 SFF Ada Generation
  was visible as `cuda:1` but was not benchmarked.
- The TS1 evaluation used dynamic `(s, S)`, 32 episodes, horizon 64, one warm-up
  and five timed evaluations per batch size, with trajectories, retained rollout
  results, and node/SKU records disabled.
- Timing used CUDA events with synchronized completion. Memory is peak PyTorch
  allocated device memory, not total device usage or reserved allocator memory.

| Batch size | Median environment steps/second | Speedup over batch 1 | Peak allocated bytes |
| --- | ---: | ---: | ---: |
| 1 | 388.36 | 1.00x | 1,361,408 |
| 8 | 2,965.76 | 7.64x | 9,905,152 |
| 32 | 10,807.77 | 27.83x | 39,315,968 |

Focused validation: **2 passed, 1 failed**, in 72.12 seconds.

- TS1 Monte Carlo scaling passed.
- Configured policy-input resolver plus dynamic `(s, S)` CUDA residency passed.
- The eight-step baseline synchronized-rollout gate failed, reporting nine
  `aten::nonzero` events and associated `cudaStreamSynchronize` and device-to-host
  copies inside `inventory_lab.rollout.synchronized_cycle`.

Boolean selection in `sim/transition.py`'s cumulative on-hand metric and
`sim/kpi.py`'s average inventory calculation are concrete suspects. Attribute
events to their callers before claiming the complete root cause is established.

Source inspection also found full pipeline zero/shift/copy operations in
`sim/transition.py`, full-horizon trajectory allocations in `sim/rollout.py`,
and retained device trajectory clones followed by concatenation and CPU export.
Their performance impact has not yet been measured. No GPU speedup from
compilation or a circular pipeline has been demonstrated.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/math_appendix.md`
- `docs/config_schema.md`
- `plans/gpu-simulator-improvements.md`
- `plans/simulator-review-repairs.md`

## Global Constraints

- User-authorized repair policy (September 11, 2026): resolve the existing
  blocker and allow up to five repair attempts per phase before blocking on
  repairable implementation, validation, or review failures. This overrides
  the skill's immediate-stop and three-cycle defaults for phase failures.
  Keep every attempt's evidence; use a fresh repair agent after failed gates.
  Do not edit source during validation or review. A stable passing validation
  and independent CLEAR review remain mandatory before a phase checkpoint.
  Missing authority or irreversible scope changes still require user direction.

- Preserve arrival timing, feasibility/rationing order, actual cost charging,
  warm-up accounting, KPI definitions, policy-input timing, and terminal data.
- Keep step and policy execution on-device. Never weaken profiler assertions,
  add host scalar reads, or relocate offending computation to evade a gate.
- Use explicit matched demand/lead-time inputs for CPU/GPU numerical parity.
  Preserve existing random draw ordering; do not change RNG algorithms or APIs.
- Preserve scratch/output ownership, including previously returned observations,
  final observations, KPI tensors, mutable pipeline tensors, and trajectories.
- Use existing dependencies. Compiler and circular-storage prototypes may be
  rejected on measured evidence; no performance gain is assumed in advance.
- Run phases sequentially in the assigned worktree with fresh implementation
  and independent review agents, using the implement-plan review/repair gates.
  Only the coordinator edits plan/ledger/blockers or creates local commits.
- No push, PR, merge, rebase, or edits to the launching checkout or other runs.
- CUDA gates are required. Skips do not count as passes. GPU benchmarking must
  use the existing host lock `/tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock`
  for the whole process tree. Use the same lock for functional GPU workloads.
  The coordinator's execution harness holds it around the exact commands below;
  wait for busy resources and confirm no uncoordinated GPU process before timing.
- Set `CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d` for CUDA
  validation. CPU commands explicitly override visibility with an empty value.
  Record GPU UUID, runtime, exact commands, results, and tested snapshot.
- `PLAN_RUN_DIR` is `/tmp/implement-plan-42d85b209aa4486c9ebb6dbe27bbda44-3hy9sc9m`.
  Use `UV_PROJECT_ENVIRONMENT=$PLAN_RUN_DIR/venv`, `TMPDIR=$PLAN_RUN_DIR/tmp`,
  `PYTEST_ADDOPTS=--basetemp=$PLAN_RUN_DIR/pytest`, and a run-local compiler cache.
  Verify editable imports resolve to the assigned worktree. Never sync another
  run's environment. Raw logs/profiles stay in this runtime directory.
- Known validation prerequisites are narrow: repair obsolete transition/cost
  GPU test calls, isolate invalid-action CUDA assertions in child processes,
  and fix the pre-existing import ordering in `examples/mlp/evaluate.py`.
  These belong to Phase 1, not a general test-infrastructure rewrite. Other
  simulator-repair-plan work remains out of scope.
- The agent-owned worker integration test is excluded from library-only final
  validation. Agent tests and multi-GPU/live/expensive stress suites are outside
  this plan; required CUDA coverage is the named focused and GPU selections.

## Baseline Validation Commands

Run from the assigned worktree root before Phase 1. This passing baseline tests
unaffected CPU contracts. The known failing full-cycle CUDA reproduction belongs
in Phase 1 and is not a passing-baseline command or an exempt final failure.

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -c 'import sys, inventory_lab, torch; print(sys.version); print(inventory_lab.__file__); print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q tests/unit/test_sim_state.py tests/unit/test_buffers.py tests/unit/test_graph_compiler.py tests/unit/test_kpi.py tests/unit/test_torchrl_env.py -m "not gpu and not slow"
git diff --check
```

## Phase 1 - Remove Rollout Synchronization

**Goal:** Remove dynamic index extraction and host waits from complete CUDA rollouts with trustworthy affected GPU tests.

**Status:** complete

**Depends on:** none

**Scope:**

- Remove dynamic index extraction and host waits from complete CUDA rollouts with trustworthy affected GPU tests.

**Out of scope:**

- Randomness changes, unrelated repairs, and later phases.

**Required reads:**

- `inventory-lab/src/graph/types.py`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/tests/unit/test_actions.py`
- `inventory-lab/tests/performance/test_rollout.py`

**Expected write surfaces:**

- `inventory-lab/src/graph/`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/tests/unit/test_actions.py`
- `inventory-lab/tests/unit/test_costs.py`
- `inventory-lab/tests/unit/test_transition.py`
- `inventory-lab/tests/unit/test_graph_compiler.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `inventory-lab/tests/performance/`
- `inventory-lab/tests/README.md`
- `inventory-lab/examples/mlp/evaluate.py`
- `plans/gpu-simulator-improvements.md` coordinator bookkeeping

**Implementation order:**

1. Reproduce and attribute the dynamic-index and synchronization events within
   the full cycle, including terminal KPI extraction.
2. Replace dynamic Boolean selection with compile-time integer index tensors
   or fixed-shape masked reductions, choosing the approach that preserves
   numerical behavior and existing graph conventions.
3. Cover baseline and TS1 scenarios. Retain the resolver-only gate and add or
   extend full-cycle coverage where TS1 is currently missing.
4. Exercise the vector and TorchRL adapter paths when they invoke affected
   simulator/KPI code, including episode boundaries.

5. Before broad CUDA tests, repair the obsolete transition/cost GPU test calls
   with valid policy inputs/actual parameters and meaningful matched inputs.
   Keep CPU invalid-action rejection coverage; run CUDA invalid-action cases in
   isolated subprocesses that synchronize inside the child and verify failure.
   Preserve production asynchronous assertions. Correct only the known import
   ordering violation in the MLP evaluation example for package lint.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q tests/unit/test_actions.py tests/unit/test_costs.py tests/unit/test_transition.py tests/unit/test_graph_compiler.py tests/unit/test_kpi.py tests/unit/test_warmup_metrics.py tests/unit/test_vec_env.py tests/unit/test_torchrl_env.py -m "not slow and not multi_gpu"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q -s tests/performance/test_ts1_structure.py::TestTS1MonteCarloScaling::test_dynamic_ss_monte_carlo_batch_scaling tests/performance/test_ts1_structure.py::test_warmed_configured_resolver_dynamic_ss_has_no_cuda_sync_or_d2h tests/performance/test_rollout.py::test_warmed_synchronized_rollout_cycle_has_no_cuda_sync_d2h_or_nonzero
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] The previously failing full-cycle gate passes on CUDA, with no dynamic index
  extraction, host waits, or device-to-host copies in its established range.
- [ ] Inventory metrics match independent expected values, including supplier
  exclusion, partial result batches, and warm-up periods.
- [ ] Graph, transition, KPI, and adapter tests for affected behavior pass.
- [ ] The existing TS1 scaling gate remains passing; capture updated measurements
  without attributing all throughput differences to this change automatically.

**Review focus:**

- GPU event attribution, supplier metric arithmetic, CUDA test isolation, and unchanged production validation.

## Phase 2 - Profile and Reduce Execution Overhead

**Goal:** Measure execution overhead and retain only optimizations with repeatable end-to-end benefit.

**Status:** pending

**Depends on:** Phase 1 - Remove Rollout Synchronization

**Scope:**

- Measure execution overhead and retain only optimizations with repeatable end-to-end benefit.

**Out of scope:**

- Randomness changes, unrelated repairs, and later phases.

**Required reads:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/`
- `inventory-lab/src/envs/`
- `inventory-lab/tests/unit/`
- `inventory-lab/tests/performance/`
- `inventory-lab/scripts/benchmark_gpu_simulator.py`
- `inventory-lab/README.md`
- `inventory-lab/tests/README.md`
- `docs/gpu_simulator_performance.md`
- `plans/gpu-simulator-improvements.md` coordinator bookkeeping

**Implementation order:**

1. Establish an expanded benchmark after Phase 1. Include baseline and TS1,
   batches 1/8/32/128/512 as memory permits, short and long horizons, and fixed
   and stochastic lead times. Use a constant episode count across batch sizes
   within each scaling comparison. Measure simulator-only and complete
   policy/transition/observation execution separately.
2. Record synchronized wall time, device timing, environment steps/second,
   peak allocated/reserved memory, and profiler attribution for policy,
   transitions, observations, resets, KPIs, and result materialization.
3. Use the measured hotspots to remove redundant work or temporary tensors.
   Evaluate `torch.compile` on bounded tensor sections; evaluate CUDA Graph
   capture only if remaining launch overhead warrants it. Handle in-place
   state mutation, output lifetime, RNG, and episode boundaries explicitly.
4. Measure warm-up/compilation separately from steady execution. Retain an
   eager path and avoid compiling arbitrary trusted-local policy providers as
   an incidental part of this work.

5. Add `scripts/benchmark_gpu_simulator.py` with `--suite execution`,
   `--suite pipeline`, `--suite trajectories`, `--repeats`, and `--output-dir`.
   Emit machine-readable results plus workload/GPU/runtime metadata. Execution
   coverage includes baseline/TS1, batches 1/8/32/128/512, horizons 8/64, and fixed
   and stochastic lead times. Bound the default matrix: compare 1/8/32 at 32
   total episodes and 128/512 at 512 total episodes, with horizon 8 for scaling;
   cover horizon 64 and stochastic variants at batch 32. Keep work constant
   within each comparison; do not claim speedups across different episode counts.
   Profile representative warmed workloads separately from timed measurements.
6. Compiler evaluation is a runtime-local prototype unless a bounded private
   compiled section preserves all semantics and improves the measured workload.
   Do not introduce a public compiler/runtime configuration in this plan.
   Record cold time and five warmed samples, median and spread; retain a change
   only if its median improvement exceeds both 5% and measured relative spread.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q tests/unit/test_rollout_randomness.py tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_torchrl_env.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -m "not slow and not multi_gpu"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite execution --repeats 5 --output-dir "$PLAN_RUN_DIR/phase2-benchmark"
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Report at least five timed repetitions after warm-up on the same GPU/runtime
  for before/after comparisons. Record variability and selected workloads.
- [ ] Retain optimizations only when repeatable gains exceed observed measurement
  variability and any memory/startup tradeoff is documented. Compilation is
  not a mandatory deliverable if it does not help.
- [ ] Matched-input state, rewards, and KPI parity hold; fixed-topology stochastic
  replay and Phase 1 residency gates remain passing.
- [ ] Document supported execution modes and any public runtime option introduced.

**Review focus:**

- Workload comparability, measurement integrity, eager/compiled parity, output aliasing, and RNG preservation.

## Phase 3 - Reduce Pipeline Memory Traffic

**Goal:** Reduce pipeline memory traffic while preserving the public mutable logical pipeline contract.

**Status:** pending

**Depends on:** Phase 2 - Profile and Reduce Execution Overhead

**Scope:**

- Reduce pipeline memory traffic while preserving the public mutable logical pipeline contract.

**Out of scope:**

- Randomness changes, unrelated repairs, and later phases.

**Required reads:**

- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/buffers.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/policies/dynamic_ss.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/`
- `inventory-lab/tests/unit/`
- `inventory-lab/tests/property/`
- `inventory-lab/tests/performance/`
- `inventory-lab/scripts/benchmark_gpu_simulator.py`
- `docs/math_appendix.md`
- `docs/gpu_simulator_performance.md`
- `inventory-lab/tests/README.md`
- `plans/gpu-simulator-improvements.md` coordinator bookkeeping

**Implementation order:**

1. Measure pipeline zeroing, shifting, copying, and reduction costs across
   batch sizes and lead-time depths before changing storage.
2. Prototype simulator-owned circular storage that consumes and clears the
   arrival bucket and inserts shipments into their future arrival slots.
   Keep cursor updates and indexing free of host synchronization.
3. Define logical remaining-lead-time order separately from physical storage.
   Audit public `SimState.pipeline` access, local policies, observations,
   resets, cloning, and state construction before changing its representation.
   Preserve existing logical behavior at supported boundaries; do not expose
   rotated slots under an unchanged public contract. Measure any materialization
   cost as part of the complete workload.
4. Remove obsolete scratch allocation if the new storage makes it unnecessary.
   If circular storage provides no net benefit with the required API behavior,
   retain the simpler representation and record the measured conclusion.

5. Preserve direct in-place writes and retained references to
   `SimState.pipeline`: a gathered property that returns a copy is not compatible.
   Prototype ring storage in runtime-local diagnostics, including logical
   synchronization cost. If it cannot preserve that contract and improve the
   complete workload, keep dense logical storage and reduce redundant zero/copy
   traffic there. No public pipeline API migration is authorized.
6. Extend the pipeline benchmark over batches 32/128/512 and depths 1/8/32,
   with matched deterministic overrides for old/new comparisons, plus a
   representative complete rollout. Keep rejected prototypes out of source.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q tests/unit/test_sim_state.py tests/unit/test_buffers.py tests/unit/test_transition.py tests/unit/test_observations.py tests/unit/test_dynamic_ss_policy.py tests/unit/test_rollout_randomness.py tests/property/test_invariants.py tests/performance/test_rollout.py -m "not slow and not multi_gpu"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite pipeline --repeats 5 --output-dir "$PLAN_RUN_DIR/phase3-benchmark"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q -s tests/performance/test_ts1_structure.py::TestTS1MonteCarloScaling::test_dynamic_ss_monte_carlo_batch_scaling tests/performance/test_ts1_structure.py::test_warmed_configured_resolver_dynamic_ss_has_no_cuda_sync_or_d2h tests/performance/test_rollout.py::test_warmed_synchronized_rollout_cycle_has_no_cuda_sync_d2h_or_nonzero
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Compare against a small shift-based reference using explicit demand and
  lead-time tensors for multiple wraps, `L_max=1`, maximum lead time, stochastic
  bucket assignments, overlapping arrivals, and full/partial resets.
- [ ] Arrivals, pipeline totals, inventory, costs, observations, and KPIs agree
  within established float32 tolerances; untouched reset rows remain unchanged.
- [ ] Demonstrate reduced redundant pipeline traffic without reintroducing CUDA
  sync. Apply Phase 2 measurement thresholds before claiming a speedup; record
  rejection evidence for a ring prototype that cannot satisfy compatibility.
- [ ] Update state/API and mathematical documentation if representation changes.

**Review focus:**

- Public tensor write-through and aliasing, lead-time off-by-one errors, reset masks, and measured total cost.

## Phase 4 - Bound GPU Trajectory Storage

**Goal:** Provide optional bounded device trajectory recording with explicit field selection and compatible default output.

**Status:** pending

**Depends on:** Phase 3 - Reduce Pipeline Memory Traffic

**Scope:**

- Provide optional bounded device trajectory recording with explicit field selection and compatible default output.

**Out of scope:**

- Randomness changes, unrelated repairs, and later phases.

**Required reads:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/regression/test_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/evaluation/`
- `inventory-lab/tests/performance/`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/scripts/benchmark_gpu_simulator.py`
- `inventory-lab/README.md`
- `inventory-lab/tests/README.md`
- `docs/config_schema.md`
- `docs/gpu_simulator_performance.md`
- `plans/gpu-simulator-improvements.md` coordinator bookkeeping

**Implementation order:**

1. Measure peak memory with trajectories on/off across horizons and episode
   counts, including cloning, concatenation, and final export peaks.
2. Add an explicit bounded recording path with field selection and chunk size.
   Keep the existing trajectory-enabled default's complete field set, logical
   ordering, and returned CPU tensor contract. Chunking may bound device memory
   while the complete returned result still grows in host memory; document that
   distinction.
3. Transfer completed chunks at an explicit recording boundary, using pinned
   host storage and asynchronous copies where supported. Bound the number of
   in-flight chunks, retain source buffers until completion, and apply
   backpressure before reuse. Avoid retaining every completed device trajectory
   or constructing a final full-result GPU concatenation.
4. Keep simulator computation ranges distinct from intentional recording/export
   ranges. Preserve the existing trajectories-off residency gate and measure
   the entire recording-enabled path, including transfer/backpressure costs.
5. Cover standalone evaluation integration and artifact round trips. Preserve
   existing distributed trajectory restrictions.

6. Fix the public opt-in API: add keyword-only
   `trajectory_fields: tuple[str, ...] | None = None` and
   `trajectory_chunk_size: int | None = None` to rollout and evaluation entry
   points. None selects all nine existing fields and the current full-horizon
   path respectively. Reject empty/duplicate/unknown field selections, Boolean
   or nonpositive chunk sizes, and recording options when storage is disabled.
   Preserve all defaults; do not add CLI flags or scenario configuration.
7. Use at most two in-flight device chunks and bounded pinned staging, with
   explicit completion before buffer reuse or return. CPU recording uses direct
   copies. Omit expensive detailed recording calculations for unselected fields
   when doing so leaves RNG consumption and simulator diagnostics unchanged.
8. Preserve full-field artifact schema version 2. Selective artifacts use
   version 3 with explicit `selected_fields`, logical field order, and only the
   selected tensors. Validate field names, shapes, and identical selections
   across rollout groups before persistence writes. Document both schemas and
   add artifact round-trip/invalid-selection coverage. No agent schema changes.
9. Trajectory benchmarks compare fixed batch/chunk sizes as horizon and episode
   count increase, recording attributable trajectory allocation separately from
   total GPU allocated/reserved memory and host result growth.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q tests/performance/test_rollout.py tests/regression/test_evaluation.py tests/unit/test_warmup_metrics.py tests/unit/test_rollout_randomness.py tests/unit/test_rollout_forecast.py -m "not slow and not multi_gpu"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite trajectories --repeats 5 --output-dir "$PLAN_RUN_DIR/phase4-benchmark"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q -s tests/performance/test_ts1_structure.py::TestTS1MonteCarloScaling::test_dynamic_ss_monte_carlo_batch_scaling tests/performance/test_ts1_structure.py::test_warmed_configured_resolver_dynamic_ss_has_no_cuda_sync_or_d2h tests/performance/test_rollout.py::test_warmed_synchronized_rollout_cycle_has_no_cuda_sync_d2h_or_nonzero
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Selected fields match the existing recorder for matched inputs and policies;
  default recording preserves all current fields, shapes, dtypes, and ordering.
- [ ] Validate partial final chunks/batches, warm-up, resets, multiple episode
  cycles, buffer lifetime, and transfer completion before CPU consumption.
- [ ] For fixed batch and chunk sizes, GPU trajectory storage remains bounded as
  horizon and collected episode count increase. Report peak total device memory
  separately so unrelated retained results are not hidden.
- [ ] Trajectories-off performance and behavior remain intact. Document throughput
  tradeoffs, host memory growth, and configuration/API changes.

**Review focus:**

- Chunk buffer lifetime, bounded allocation, field/schema validation, export completeness, and unchanged default behavior.

## Final Validation Commands

Run from the assigned worktree. CPU visibility is disabled for the complete
library functional suite; CUDA functional and profiler coverage runs separately
under the shared lock. The known obsolete GPU tests and invalid-input process
isolation are repaired in Phase 1 before either broad CUDA selection. Missing
hardware/dependencies, failed commands, and unexplained skips block completion.

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q --ignore=tests/regression/test_agent_treatment_worker.py -m "gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -q -s tests/performance/test_ts1_structure.py::TestTS1MonteCarloScaling::test_dynamic_ss_monte_carlo_batch_scaling tests/performance/test_ts1_structure.py::test_warmed_configured_resolver_dynamic_ss_has_no_cuda_sync_or_d2h tests/performance/test_rollout.py::test_warmed_synchronized_rollout_cycle_has_no_cuda_sync_d2h_or_nonzero
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite execution --repeats 5 --output-dir "$PLAN_RUN_DIR/final-execution"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite pipeline --repeats 5 --output-dir "$PLAN_RUN_DIR/final-pipeline"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite trajectories --repeats 5 --output-dir "$PLAN_RUN_DIR/final-trajectories"
git diff --check
```

## Final Integration Report

Report the source/run bases, phase checkpoints, isolated worktree and branch,
validation evidence, and independent final review. Include before/after results
for synchronization, execution, pipeline, and recording on matched workloads;
distinguish measured wins from rejected prototypes. Include GPU/runtime identity,
cold/warmed timing, memory accounting, compatibility decisions, and remaining
limitations. This branch is ready for later authorized integration only after
all gates pass; the integration target is not modified by this run. Randomness
improvements and other runs' validation are not claimed here.
