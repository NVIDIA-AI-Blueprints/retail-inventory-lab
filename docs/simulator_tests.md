# docs/simulator_tests.md

## Purpose

This document defines the required testing strategy for the GPU-native inventory simulator, baseline policies, vectorized environment interface, and early RL integration.

The purpose of testing is to validate **model correctness, numerical stability, reproducibility, and GPU execution behavior**.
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

- unit
- property
- smoke
- regression
- performance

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
- `(s, S)` policy logic
- observation assembly helpers
- action decoding helpers

### Example unit tests

#### Graph compiler

- network with 1 supplier, 1 warehouse, 3 retailers compiles to expected indices
- arbitrary node ordering in YAML still produces stable indexed mapping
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

#### `(s, S)` baseline

- node orders when inventory position falls below `s`
- order-up-to quantity matches `S - inventory_position`
- no order when inventory position is already at or above `s`
- config with `s >= S` is rejected

---

## Property Tests

Property tests validate invariants over many randomized cases.

### Required invariants

1. inventory does not become negative unless explicitly modeled otherwise
2. shipments do not exceed available inventory unless explicitly allowed
3. total allocation obeys upstream capacity constraints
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

Smoke tests validate short end-to-end execution.

### Required smoke tests

1. one batched rollout on GPU with reference scenario config
2. one `(s, S)` baseline evaluation run on GPU
3. one observation and action pass through vectorized environment interface
4. one centralized MLP forward pass with matching observation/action shapes
5. one tiny PPO update step with minimal rollout batch

### Smoke test philosophy

Smoke tests should be fast enough to run frequently.
They should catch shape mismatches, device errors, invalid config wiring, and gross semantic breakage.

When topology, graph compilation, or scenario wiring changes, smoke validation should cover both the baseline graph and the largest maintained scenario that is expected to stay healthy. In the current repo, that means the baseline structure plus `test_structure_1` when scaled-network behavior is in scope.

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

For the paper-style scenario and a fixed `(s, S)` policy, verify that KPI outputs stay within tolerances for:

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

Performance tests live co-located with their feature test files (e.g.
``tests/test_rollout.py::TestLargeScale``,
``tests/test_ts1_structure.py::TestTS1LargeScale``) and are tagged with
``@pytest.mark.performance`` plus ``@pytest.mark.slow`` and/or
``@pytest.mark.gpu`` as appropriate. ``tests/performance/`` is intentionally
empty; do not run ``pytest tests/performance/``. Select the layer by marker
instead:

```
python -m pytest -m performance      # all throughput-sensitive tests
python -m pytest -m "performance and gpu"
python -m pytest -m "slow"           # heavy tests regardless of layer
```

---

## Required First-Milestone Tests

The first milestone is the simulator core.
At minimum, the following must pass:

1. paper-style config validates
2. graph compiler produces stable indexed tensors
3. fixed lead-time arrivals occur on the right day
4. normal demand sampler runs on GPU
5. proportional rationing conserves stock
6. decomposed costs match hand-computed toy case
7. `(s, S)` baseline generates valid actions
8. one seeded batched GPU rollout completes without CPU fallback

---

## Acceptance Tests by Milestone

## Milestone 1: Simulator Core

Done means:

- all required unit tests for graph, pipeline, demand, rationing, and cost pass
- property tests for conservation and nonnegativity pass
- one seeded GPU rollout smoke test passes

## Milestone 2: Baseline Evaluation

Done means:

- `(s, S)` baseline runs from config
- Monte Carlo KPI aggregation works
- regression tolerances are established for reference scenario

## Milestone 3: RL Integration

Done means:

- vectorized environment API returns correct shapes and device placement
- centralized MLP forward path is validated
- one tiny PPO update step runs end-to-end
- no wrapper-owned simulator semantics are introduced

## Milestone 4: Experiment Orchestration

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
- `test_ss_policy_orders_up_to_S_when_below_s()`
- `test_seeded_gpu_rollout_reference_scenario_reproducible()`
- `test_vectorized_env_observation_shape_matches_schema()`

---

## Test Execution Guidance for Claude

When changing core simulator logic, Claude should run or specify running:

1. affected unit tests
2. at least one property or invariant test if transition semantics changed
3. one seeded smoke rollout on GPU
4. one baseline sanity check if action or cost logic changed
5. one throughput-sensitive check if the hot path changed

When changing graph compilation, topology wiring, or scaled-scenario coverage, Claude should also run or specify running:

1. `python -m pytest tests/test_graph_compiler.py`
2. `python -m pytest tests/test_ts1_structure.py`
3. `python -m pytest -m smoke` only after confirming the intended scaled-network tests are marked for smoke selection, otherwise use explicit test paths
4. at least one scaled-network rollout-oriented check when larger `N`, `E`, `K`, or `|F|` could affect memory use or shape logic differently from the baseline graph

Claude must report:

- tests run
- tests not run
- known gaps
- whether semantics, reproducibility, or throughput remain uncertain

