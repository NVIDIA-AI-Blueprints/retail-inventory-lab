# Simulator Testing Guide

## Purpose

This document defines the required testing strategy for the GPU-native inventory
simulator, baseline policies, vectorized environment interface, and agent policy
discovery.

The purpose of testing is to validate **model correctness, numerical stability,
reproducibility, and GPU execution behavior**.
A learning curve is not evidence that the simulator is correct.

---

## Testing Doctrine

Every test should answer one or more of these questions:

- Is the sequential decision model implemented correctly?
- Does the transition function preserve required invariants?
- Are state, action, and reward semantics explicit and stable?
- Does the GPU-batched path produce the same semantics as small reference cases?
- Do baseline policies behave sensibly on controlled scenarios?
- Are changes introducing performance or reproducibility regressions?

Tests should be organized into:

- `tests/unit/`
- `tests/property/`
- `tests/regression/`
- `tests/performance/`

Short end-to-end checks may be marked `smoke`, but they should live beside the
component or behavior they protect rather than in a separate smoke directory.

## Validation Command Tiers

Use the narrowest tier that answers the current question, and avoid stacking a
marker subset with a later full-suite run unless the subset is being used as a
fail-fast diagnostic.

1. **Bootstrap / environment:** `uv run python -m pytest --collect-only` and
   `uv run python -m ruff check src tests` prove tests import and static lint passes.
   Run once per fresh clone or session, then cite the result in paired
   workflows.
2. **Fast pre-change baseline:** `uv run python -m pytest -m "not gpu and not slow"`
   gives a quick before-edit regression signal.
3. **Focused diagnostics:** run affected test paths or markers such as
   `-m smoke`, `-m gpu`, `-m property`, or `-m performance` to isolate failures
   while developing.
4. **Scaled-network gate:** when topology, graph compilation, or scenario wiring
   changes, cover `tests/performance/test_ts1_structure.py` and `tests/performance/test_ts2_structure.py`
   if present. A successful full-suite run may be cited as this coverage;
   otherwise run the explicit paths once.
5. **Universal closeout:** `uv run python -m pytest -v` plus
   `uv run python -m ruff check src tests` is the merge-oriented bar. It subsumes
   smoke, GPU-marked, and explicit scaled-network tests when it ran in the same
   environment with the required GPU visibility.

---

## Unit Tests

Unit tests validate isolated components with small, explicit inputs.

### Required unit coverage

- config validation
- graph-to-tensor compilation
- pipeline bucket shifting
- arrival processing
- demand samplers
- lead-time samplers
- proportional rationing
- shipment clipping and capacity enforcement
- lost-sales logic
- backorder logic when added
- cost decomposition
- KPI aggregation helpers
- atomic policy-input snapshot resolution
- dynamic `(s, S)` policy formula and action logic
- observation assembly helpers
- action decoding helpers

### Example unit tests

#### Graph compiler

- network with 1 supplier, 1 warehouse, 3 retailers compiles to expected indices
- arbitrary row ordering in `compiled_nodes.csv` still produces stable indexed mapping
- invalid edge endpoint raises schema/compiler error

#### Pipeline mechanics

- fixed lead-time bucket shift delivers units after exact number of steps
- arrivals due at time `t` move into available inventory before demand is applied
- zero lead-time behavior is either disallowed or explicitly defined and tested

#### Demand sampler

- normal demand respects mean/std settings statistically over many samples
- nonnegative clamp is applied correctly
- integer rounding semantics are explicit and tested
- fixed seed yields reproducible tensor samples within documented limits

#### Proportional rationing

- total allocated quantity never exceeds available stock
- all allocations are nonnegative
- proportions match expected ratios within tolerance
- degenerate zero-demand and zero-stock cases are handled cleanly

#### Cost decomposition

- holding, lost-sales, fixed-order, variable-order, and shipping components each match expected hand-computed values
- reward equals negative total cost when configured that way
- cost decomposition remains available even when scalar reward is consumed downstream

#### Dynamic `(s, S)` policy

- the strict policy config accepts exactly `kind: dynamic_ss_policy`
- configured defaults publish a complete snapshot, and invalid provider output
  leaves the prior snapshot unchanged
- hand-computed `q0`, `alpha`, `Q`, `s`, and `S` match the documented formula
- inventory position at the inclusive `s` boundary orders up to `S`; values
  above `s` emit no request
- only the primary action slot is populated, while feasibility remains
  simulator-owned
- maintained experiments use explicit initial inventory and omitted
  non-supplier node/SKU entries start at zero

---

## Property Tests

Property tests validate invariants over many randomized cases.

### Required invariants

1. inventory does not become negative unless explicitly modeled otherwise
2. shipments do not exceed available inventory unless explicitly allowed
3. total allocation obeys supplier and shared-pool capacity constraints
4. pipeline quantities are conserved across bucket shifts except for delivered arrivals
5. lost sales and backorders are mutually consistent with scenario flags
6. cost components are finite when state and action inputs are finite
7. masks preserve invalid-node or invalid-edge exclusion correctly
8. batched resets only modify environments indicated by reset mask

### Strongly recommended properties

- increasing holding cost does not change transition semantics
- changing random seed changes stochastic realization but not deterministic bookkeeping
- small CPU reference implementation and GPU batched implementation agree on tiny scenarios
- deterministic scenarios produce identical trajectories under repeated rollout with same action sequence

---

## Smoke Tests

Smoke-marked tests validate short end-to-end execution.

### Required smoke tests

1. one batched rollout on GPU with reference scenario config
2. one config-selected dynamic `(s, S)` evaluation run on GPU
3. one observation and action pass through vectorized environment interface
4. one centralized MLP forward pass with matching observation/action shapes
5. one tiny PPO update step with minimal rollout batch

### Smoke test philosophy

Smoke tests should be fast enough to run frequently.
They should catch shape mismatches, device errors, invalid config wiring, and gross semantic breakage.

When topology, graph compilation, or scenario wiring changes, smoke validation should cover the baseline graph and at least one maintained scaled scenario expected to stay healthy. In the current repo, the full scaled-network gate covers both `test_structure_1` and `test_structure_2` when scaled-network behavior is in scope.

Smoke selection is not the same as full scaled-network validation. Use
`pytest -m smoke` for quick end-to-end diagnostics, and use the explicit
scaled-network paths or the full suite for the scaled gate.

---

## Regression Tests

Regression tests protect simulator semantics and known-good scenario behavior.

### Required regression categories

#### Seeded reference trajectory regression

For a small deterministic or seeded scenario, record a reference rollout and check:

- inventory path
- arrivals path
- demand path if deterministic replay is used
- total cost and cost decomposition
- terminal flags

#### Baseline KPI regression

For the paper-style scenario and the config-selected dynamic `(s, S)` policy,
verify that KPI outputs stay within tolerances for:

- total cost
- fill rate
- lost sales
- stockout count
- average inventory
- CVaR or VaR if enabled

#### Throughput-sensitive regression

Track changes in:

- steps per second
- effective envs stepped per second
- memory footprint
- rollout wall time

Use broad tolerance bands early, then tighten them as implementation stabilizes.

---

## Performance Tests

Performance tests exist to verify that the simulator remains GPU-native and scalable.

### Required measurements

- number of parallel environments stepped per second
- rollout generation time for fixed horizon and batch size
- GPU memory usage
- CPU utilization during rollout generation
- time split across stepping, policy forward pass, and logging

The maintained TS1 Monte Carlo scaling regression uses deterministic dynamic
`(s, S)`, 32 episodes of 64 steps, no trajectory storage, and allocated batch
sizes 1, 8, and 32. For each size it warms once, resets peak CUDA memory, and
times five evaluations with CUDA events and synchronized event completion. It
reports median environment-steps per second, speedup versus batch size 1, and
peak allocated CUDA bytes. The test requires monotonic median throughput and at
least 1.25x speedup at batch size 32. It is marked `gpu` and `performance`, and
skips when CUDA is unavailable rather than treating CPU execution as evidence.

The synchronized-rollout CUDA profiler regression warms the baseline workload,
then profiles the named fixed-horizon product-cycle range before result
materialization. It rejects CUDA synchronization, device-to-host copies, and
`aten::nonzero` dynamic-index extraction inside that range. The test skips when
CUDA is unavailable; a CPU pass is not evidence for this device-residency gate.

### Performance test design rules

- profile the simulator separately from the trainer when possible
- compare small and large batch sizes
- test single-GPU first
- distinguish correctness regressions from throughput regressions

### Performance red flags

- large drop in envs-per-second after a seemingly minor logic change
- high CPU utilization during rollout generation
- frequent device synchronization in the hot path
- memory growth inconsistent with batch size changes

### Performance test discovery

Performance-heavy modules live under ``tests/performance/`` (e.g.
``tests/performance/test_rollout.py::TestLargeScale`` and
``tests/performance/test_ts1_structure.py::TestTS1LargeScale``). Individual
throughput-sensitive tests remain tagged with ``@pytest.mark.performance`` plus
``@pytest.mark.slow`` and/or ``@pytest.mark.gpu`` as appropriate. Prefer marker
selection when you want only the throughput-sensitive subset:

```
uv run python -m pytest tests/performance   # performance-layer modules
uv run python -m pytest -m performance      # throughput-sensitive tests only
uv run python -m pytest -m "performance and gpu"
uv run python -m pytest -m "slow"           # heavy tests regardless of layer
```

---

## Required Core Simulator Tests

At minimum, the following must pass:

1. paper-style config validates
2. graph compiler produces stable indexed tensors
3. fixed lead-time arrivals occur on the right day
4. normal demand sampler runs on GPU
5. proportional rationing conserves stock
6. decomposed costs match hand-computed toy case
7. the dynamic `(s, S)` policy generates valid actions from the current atomic
   policy-input snapshot
8. one seeded batched GPU rollout completes without CPU fallback

---

## Acceptance Test Groups

## Simulator Core

Done means:

- all required unit tests for graph, pipeline, demand, rationing, and cost pass
- property tests for conservation and nonnegativity pass
- one seeded GPU rollout smoke test passes

## Baseline Evaluation

Done means:

- the strict `kind: dynamic_ss_policy` config builds the dynamic `(s, S)` policy
- the observation, action, and charged costs use the same atomic policy-input
  snapshot
- Monte Carlo KPI aggregation works
- regression tolerances are established for reference scenario

## RL Integration

Done means:

- vectorized environment API returns correct shapes and device placement
- centralized MLP forward path is validated
- one tiny PPO update step runs end-to-end
- no wrapper-owned simulator semantics are introduced

## Experiment Orchestration

Done means:

- experiment manifests are reproducible
- agent workflows can summarize or compare runs without mutating simulator behavior
- orchestration failures do not corrupt simulator outputs

---

## Reference Test Naming Guidance

Prefer explicit names, for example:

- `test_graph_compile_paper_reference_network()`
- `test_fixed_lead_time_pipeline_shift_exact_delivery_day()`
- `test_proportional_rationing_never_exceeds_available_stock()`
- `test_dynamic_ss_policy_orders_up_to_S_at_inclusive_boundary()`
- `test_seeded_gpu_rollout_reference_scenario_reproducible()`
- `test_vectorized_env_observation_shape_matches_schema()`

---

## Test Execution Guidance for Agents

When changing core simulator logic, agents should run or specify running:

1. affected unit tests
2. at least one property or invariant test if transition semantics changed
3. one seeded smoke rollout on GPU
4. one baseline sanity check if action or cost logic changed
5. one throughput-sensitive check if the hot path changed

When changing graph compilation, topology wiring, or scaled-scenario coverage, agents should also run or specify running:

1. `uv run python -m pytest tests/unit/test_graph_compiler.py` as the focused compiler
   diagnostic.
2. `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py`
   if the full suite is not being run for closeout.
3. `uv run python -m pytest -m smoke` only as a fail-fast diagnostic after confirming
   the intended scaled-network tests are marked for smoke selection.
4. at least one scaled-network rollout-oriented check when larger `N`, `E`, `K`,
   or `|F|` could affect memory use or shape logic differently from the
   baseline graph.

If `uv run python -m pytest -v` ran successfully in the same environment,
report that it covered the smoke and scaled-network tests instead of rerunning
those subsets.

Agents must report:

- tests run
- tests not run
- known gaps
- whether semantics, reproducibility, or throughput remain uncertain

## Device and optional dependency selection

The shared module-scoped `device` fixture always collects a CPU instance and a
`gpu`-marked CUDA instance. CUDA cases skip when unavailable; `-m "not gpu"`
selects CPU coverage even on GPU hosts. GPU-specific tests use `gpu_device` and
an explicit `gpu` mark. Nonfinite CUDA action rejection runs in fresh, bounded
Python subprocesses, synchronizes inside each child, and checks the assertion
message; healthy decoding and profiler tests remain in the parent process.

Library integration CI installs `[dev,torchrl]` and excludes the agent-owned
`tests/regression/test_agent_treatment_worker.py`. The complete TorchRL adapter
module covers baseline/TS1 and KPIs on/off, including `check_env_specs` and eight
steps across episode boundaries. Release dependency checks build this checkout's
wheel, use fresh Python 3.11 CPU environments, and retain commands, versions,
import paths, and logs under the supplied output directory:

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode minimal --output-dir /tmp/inventory-minimal
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir /tmp/inventory-torchrl
```

Minimal mode verifies installed core imports, a CPU vector reset/step, and the
missing-extra factory error without installing TorchRL. Bounds mode resolves the
latest available patch in TorchRL 0.8 and 0.12 with compatible Torch/TensorDict,
runs the complete adapter module against the wheel, and rejects missing tests or
skips. Dependency installation failures and unavailable wheels are failures;
CPU CI does not satisfy the separate actual-CUDA release gates.
