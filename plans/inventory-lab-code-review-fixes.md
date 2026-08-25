# Inventory Lab Simulator Review Follow-up Fixes

## Goal

Resolve the current simulator-primary review findings while retaining the
existing dynamic `(s, S)` policy calculation. Align the mathematical appendix
with that deliberate heuristic, correct stockout-event reporting, fail closed
on unsupported finite supplier inventory, and remove per-period terminal-index
extraction from the synchronized rollout hot path.

## Execution State

**Current Phase:** Phase 2 - Reject unsupported finite supplier inventory
**Status:** pending
**Next Phase:** Phase 3 - Remove per-period rollout terminal synchronization
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `docs/math_appendix.md`
- `docs/config_schema.md`
- `inventory-lab/tests/README.md`
- `plans/inventory-lab-code-review-fixes.md`

## Global Constraints

- `inventory-lab/src/sim/` remains the source of truth for physical state,
  actual demand and lead times, transitions, feasibility, charged costs,
  rewards, and KPIs.
- Preserve the current dynamic `(s, S)` implementation. Its heuristic
  constant-mean-lead-time proxy standard deviation is exactly
  `sigma_d * sqrt(mu_l)`, equivalently proxy variance
  `variance_LD_proxy = mu_l * sigma_d^2`. Do not describe this proxy as the
  general variance of demand over stochastic lead time. The heuristic
  intentionally does not use policy-visible lead-time variance `sigma_l^2` in
  `q0`, `alpha`, `Q`, `s`, `S`, or actions.
- Lead-time forecast sigma remains part of `PolicyInputs` and observations. It
  continues to describe forecast uncertainty for other policies and does not
  change the scenario-owned actual lead-time process.
- Do not change `inventory-lab/src/policies/dynamic_ss.py` in this plan.
- `stockout_events` means the per-episode count of retailer/SKU/period cells
  with positive lost sales. It must equal the existing
  `stockout_node_sku_days` accumulator exactly, not `1 - service_level`.
- Preserve the existing service-level formula exactly:
  `service_level = 1 - stockout_events / (measured_steps * num_retailers * num_skus)`.
  Its denominator includes every compiled retailer/SKU cell in the measured
  window, including cells with no positive demand or lost sales.
- Retain `stockout_node_sku_days` as the explicit descriptive record field and
  retain `stockout_events` as the supported evaluation metric and count alias.
  Do not add a new stockout-rate metric in this plan.
- The supported supplier model is an external production source: supplier
  on-hand inventory is not a finite physical stock balance and supplier-sourced
  shipments are not deducted from on-hand inventory. `mode="uncapacitated"`
  has no outbound production limit; `mode="capacitated"` uses the existing
  positive `capacity_per_period` limit.
- Keep the required `infinite_stock` field for the current scenario schema, but
  accept only the strict Boolean value `true`. Reject `false`, integer Boolean
  impostors, and string values during configuration validation. Require
  `capacity_per_period: null` for `mode="uncapacitated"`; require a finite,
  strictly positive `capacity_per_period` for `mode="capacitated"`. Finite
  supplier inventory, supplier replenishment, and supplier stock deduction are
  out of scope.
- Standalone `run_rollout()` owns synchronized fixed-horizon batches. All rows
  begin together, advance once per loop iteration, terminate together at the
  configured horizon, and reset together between direct multi-cycle batches.
- Replace per-period `torch.where(done_mask)`/dynamic terminal-index extraction
  with host-side fixed-horizon cycle control. Preserve episode ordering, seed
  placement, partial final-cycle surplus-row behavior, warmup measurement,
  trajectory capture, KPI values, and fixed-topology replay metadata.
- A horizon of `T` executes exactly `T` transitions and terminates when the
  post-transition time reaches `t >= T`; do not preserve the appendix's current
  erroneous `t > T` wording.
- Do not weaken external policy-input validation, mutate actual stochastic
  processes, change cost or reward definitions, add dependencies, add
  compatibility loaders, or edit generated experiment artifacts.
- CPU validation and independent review define implementation completion. CUDA
  validation is a separate deferred gate and cannot be claimed on CPU-only
  hardware.
- Phase 3 claims removal of a proven synchronization anti-pattern, not a
  measured throughput improvement attributable to that phase. Any later speedup
  claim requires a separate comparable pre/post measurement on the same GPU,
  runtime, workload, batch size, horizon, and trajectory setting.

## Baseline Validation Commands

Run from the repository root before Phase 0:

```bash
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
git diff --check
```

## Phase 0 - Align the dynamic policy contract

**Goal:** The mathematical appendix and regression tests explicitly define the
existing dynamic `(s, S)` heuristic without a policy-visible lead-time-variance
contribution, with no policy implementation change.

**Status:** complete

**Depends on:** none

**Scope:**

- Replace the lead-time-demand variance equation in the dynamic-policy section
  with a clearly labeled constant-mean-lead-time heuristic proxy
  `variance_LD_proxy = mu_l * sigma_d^2` and the equivalent proxy standard
  deviation `sigma_LD_proxy = sigma_d * sqrt(mu_l)`.
- State explicitly that `sigma_l` remains observed but is intentionally ignored
  by this heuristic; changing only `sigma_l` must not change `q0`, `alpha`,
  `Q`, `s`, `S`, or actions.
- Distinguish this policy approximation from the actual stochastic lead-time
  sampler, which continues to use configured actual lead-time standard
  deviation.
- State that the proxy is not the general variance of demand accumulated over a
  stochastic lead time.
- Add a focused regression test that varies only policy-visible lead-time sigma
  and proves identical reorder levels and actions.
- Preserve existing hand-computed reorder-level tests using the retained
  formula.

**Out of scope:**

- Any edit to `inventory-lab/src/policies/dynamic_ss.py`.
- Adding the `mu_d^2 * sigma_l^2` term, changing forecast tensors, changing
  actual lead-time sampling, or redesigning the policy.

**Required reads:**

- `docs/math_appendix.md`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`

**Expected write surfaces:**

- `docs/math_appendix.md`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Update only the dynamic-policy equations and explanatory text in the
   mathematical appendix.
2. Add the sigma-invariance regression without modifying policy code.
3. Run the focused test, lint, and whitespace gates.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_dynamic_ss_policy.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check tests/unit/test_dynamic_ss_policy.py
git diff --check
```

**Acceptance checks:**

- [ ] The appendix contains no dynamic `(s, S)` lead-time-demand variance term
      proportional to `sigma_l^2`.
- [ ] The retained variance and standard-deviation equations are labeled as a
      constant-mean-lead-time heuristic proxy, not as the exact stochastic
      lead-time-demand distribution.
- [ ] The appendix states that lead-time forecast sigma remains observable but
      is deliberately unused by this heuristic.
- [ ] A test with identical state, demand moments, lead-time mean, and costs but
      unequal lead-time sigma produces identical `q0`, `alpha`, `Q`, `s`, `S`,
      and actions.
- [ ] `git diff --name-only` for the phase does not include
      `inventory-lab/src/policies/dynamic_ss.py`.

**Review focus:**

- Documentation-to-code equivalence, separation of policy approximation from
  actual lead-time sampling, and prevention of an accidental policy change.

## Phase 1 - Correct stockout event reporting

**Goal:** Every persisted and summarized `stockout_events` value is the actual
per-episode stockout node/SKU-day count.

**Status:** complete

**Depends on:** Phase 0 - Align the dynamic policy contract

**Scope:**

- Populate `stockout_events` from `stockout_node_sku_days` during episode-record
  flattening.
- Preserve `service_level` as the normalized service metric and remove its use
  as the source of `stockout_events`.
- Ensure empty and non-empty `episodes.parquet` schemas expose both
  `stockout_node_sku_days` and the count alias `stockout_events` consistently.
- Document the exact stockout count and service-level denominator semantics.
- Add hand-computed conversion, aggregation, and saved-artifact regressions that
  distinguish an integer event count from a normalized rate.

**Out of scope:**

- Changing `stockout_steps` accumulation, service-level mathematics, lost-sales
  fulfillment, or adding a stockout-rate metric.
- Rewriting prior generated results.

**Required reads:**

- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`

**Expected write surfaces:**

- `docs/math_appendix.md`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Correct the episode-record mapping and define the public KPI semantics in
   the mathematical appendix.
2. Make the empty reporting schema match non-empty episode records.
3. Add conversion and summary tests with a known count and unequal
   `1 - service_level` value.
4. Add a saved-Parquet schema/value regression.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_kpi.py tests/regression/test_evaluation.py tests/regression/test_tracking.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/evaluation/monte_carlo.py src/evaluation/reporting.py tests/regression/test_evaluation.py tests/regression/test_tracking.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] An episode with six stockout node/SKU-days records
      `stockout_node_sku_days == 6` and `stockout_events == 6` even when
      `1 - service_level` is not six.
- [ ] `service_level` remains bounded in `[0, 1]` and retains its existing
      denominator of measured steps times all compiled retailer/SKU cells,
      including cells with no positive demand or lost sales.
- [ ] The appendix defines
      `stockout_events == stockout_node_sku_days == sum(1[lost_sales > 0])` over
      the measured retailer/SKU/period cells and gives the exact service-level
      formula without changing its semantics.
- [ ] `_aggregate_summary()` aggregates the corrected count for the configured
      `stockout_events` metric.
- [ ] Empty and non-empty `episodes.parquet` outputs contain both stockout count
      columns.

**Review focus:**

- Metric units, alias consistency, persisted artifact schema, and avoidance of
  silent changes to service-level semantics.

## Phase 2 - Reject unsupported finite supplier inventory

**Goal:** Scenario validation accepts only the exact supported infinite-source
supplier schemas, and the supplier production modes are documented without
implying a finite supplier stock balance.

**Status:** pending

**Depends on:** Phase 1 - Correct stockout event reporting

**Scope:**

- Type `SupplierModelConfig.infinite_stock` as Pydantic `StrictBool` and require
  its value to be `true` in model validation so `false`, `0`, `1`, `"true"`, and
  `"false"` are rejected before simulator allocation.
- Retain both existing supplier modes and the current
  `capacity_per_period` behavior.
- Require `capacity_per_period` to be `null` in uncapacitated mode so an authored
  but ignored limit cannot misrepresent simulator behavior.
- Require `capacity_per_period` to be finite and strictly positive in
  capacitated mode; reject zero, negative values, NaN, and infinities.
- Document that `capacitated` limits outbound production per period but does
  not introduce supplier on-hand depletion.
- Add configuration tests for both accepted modes, strict rejection of every
  non-Boolean-true `infinite_stock` value listed above, mode/capacity mismatch,
  and non-finite or non-positive capacitated limits.
- Add a transition/config boundary test confirming supported supplier shipments
  remain independent of the sentinel on-hand balance and are limited only by
  configured outbound capacity when capacitated.

**Out of scope:**

- Finite supplier inventory, supplier demand, supplier replenishment,
  production scheduling, supplier holding costs, or source-inventory
  deduction.
- Removing or renaming the required `infinite_stock` field or changing scenario
  bundle digests.

**Required reads:**

- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/rationing.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/scenarios/baseline/supplier.yaml`
- `inventory-lab/src/scenarios/ts1/supplier.yaml`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_transition.py`

**Expected write surfaces:**

- `docs/config_schema.md`
- `docs/math_appendix.md`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_transition.py`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Replace the coercive Boolean field with `StrictBool` plus an explicit
   true-value invariant while preserving the current packaged YAML shape.
2. Add accepted/rejected configuration coverage.
3. Enforce the exact mode/capacity matrix and add finite-value coverage.
4. Add the supported-mode transition boundary test.
5. Align configuration and mathematical documentation with the executable
   model.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_scenario_config.py tests/unit/test_transition.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/simulator.py tests/unit/test_scenario_config.py tests/unit/test_transition.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] `SupplierModelConfig` accepts strict Boolean `infinite_stock: true` and
      rejects `false`, `0`, `1`, `"true"`, and `"false"` for both supplier modes
      before component allocation.
- [ ] Uncapacitated mode rejects non-null `capacity_per_period`; capacitated mode
      rejects missing, zero, negative, NaN, and infinite capacity and accepts a
      finite positive capacity.
- [ ] The packaged baseline and TS1 supplier files still validate without byte
      changes.
- [ ] Uncapacitated suppliers remain exempt from on-hand rationing and
      deduction.
- [ ] Capacitated suppliers remain exempt from on-hand deduction but total
      realized outbound shipment does not exceed `capacity_per_period`.
- [ ] Documentation contains no claim that finite supplier inventory is
      supported.

**Review focus:**

- Fail-closed schema behavior, distinction between production capacity and
  inventory stock, unchanged packaged scenario identity, and absence of a
  partial finite-stock implementation.

## Phase 3 - Remove per-period rollout terminal synchronization

**Goal:** Synchronized fixed-horizon rollout cycles do not extract dynamic done
indices or branch on device terminal state during each simulated period.

**Status:** pending

**Depends on:** Phase 2 - Reject unsupported finite supplier inventory

**Scope:**

- Restructure `run_rollout()` around explicit synchronized cycles of exactly
  `episode_horizon` transitions.
- Perform terminal KPI collection, episode trimming, seed reassignment, reset,
  and trajectory-buffer clearing only at a cycle boundary.
- Use the existing static batch index vector for cycle-boundary row selection;
  do not call one-argument `torch.where`, `nonzero`, `.item()`, `.tolist()`, or
  `.cpu()` inside the per-period loop.
- Preserve direct multi-cycle calls where `num_episodes > num_envs`, including
  surplus final-cycle RNG consumption and omission of surplus episode records.
- Preserve warmup metric reset timing, trajectory period alignment, action
  metric masking, policy-input resolution, named-stream ordering, and all
  metadata fields.
- Reuse or strengthen the existing CPU semantic/replay regressions for one
  cycle, multiple cycles, a partial final cycle, warmup, and trajectory storage;
  add only assertions not already covered.
- Add a CUDA profiler regression that covers a warmed synchronized cycle before
  result materialization and rejects product-range CUDA synchronization,
  device-to-host copies, and `aten::nonzero`/dynamic terminal extraction.

**Out of scope:**

- Asynchronous per-row horizons, per-row early termination, changing
  `transition.step()` done semantics, changing randomness contract version 4,
  or changing Monte Carlo group allocation.
- Multi-GPU, multi-node, long training, or performance-threshold changes.

**Required reads:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `docs/math_appendix.md`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/README.md`
- `docs/math_appendix.md`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Reuse or strengthen the existing focused CPU regressions that already lock
   episode ordering, replay, warmup, and trajectory behavior; add only missing
   assertions rather than duplicate scenario coverage.
2. Replace per-period done-index extraction with fixed-horizon cycle control and
   static boundary indices.
3. Correct the appendix termination boundary to `t >= T` after exactly `T`
   transitions and add a focused `T=1`/general-`T` step-count assertion.
4. Add the bounded CUDA profiler regression for the per-cycle product range.
5. Update testing guidance and run focused CPU validation.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_rollout_randomness.py tests/unit/test_warmup_metrics.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -m "not gpu and not slow" -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/sim/rollout.py tests/unit/test_rollout_randomness.py tests/unit/test_warmup_metrics.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] The per-period rollout loop contains no dynamic terminal-index extraction
      and no tensor-to-Python terminal branch.
- [ ] Horizons `T=1` and `T>1` execute exactly `T` transitions, terminal KPI
      collection occurs after transition `T`, and the appendix states
      termination at `t >= T` rather than `t > T`.
- [ ] One-cycle, multi-cycle, and partial-final-cycle episode records retain
      authoritative seed order and fixed-topology replay.
- [ ] Warmup metrics begin on the same transition as before the change.
- [ ] Stored action, inventory, demand, lost-sales, cost, and lead-time
      trajectories retain their documented shapes and period alignment.
- [ ] The CUDA profiler test skips without CUDA and, when run, rejects product
      cycle synchronization, D2H copies, and dynamic terminal extraction.

**Review focus:**

- Off-by-one termination, final-cycle trimming, reset/seed identity, warmup and
  trajectory alignment, hot-path synchronization, and reproducibility scope.

## Final Validation Commands

Run from the repository root after all phases pass review and repair:

```bash
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
git diff --exit-code 480da4e48edc243f57b0cac800ee7249bb0b76a1 HEAD -- inventory-lab/src/policies/dynamic_ss.py
git diff --check
```

## Deferred GPU Validation

Eligible only after all four CPU phases, final CPU validation, and a fresh
repository-wide review pass, with the reviewed source commit checked out and no
later product changes. Run through `$validate-single-gpu-runtime` on exactly one
visible GPU. This gate is outside the CPU definition of done.

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))"
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -m "gpu and not slow" -q -p no:cacheprovider
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -m pytest tests/performance/test_ts1_structure.py::TestTS1MonteCarloScaling::test_dynamic_ss_monte_carlo_batch_scaling -q -p no:cacheprovider
```

The deferred gate passes only when the new warmed synchronized-cycle profiler
range reports no CUDA synchronization, device-to-host copy, or dynamic terminal
index extraction; the existing configured resolver/policy ranges remain clear;
and the existing TS1 batching benchmark reports monotonic throughput with at
least 1.25x speedup at batch size 32 versus batch size 1. The batching threshold
is a regression guard for the previously implemented batched evaluator; it is
not evidence of a Phase 3 throughput gain. Missing CUDA leaves the gate unrun.
Until it passes, report
`CPU implementation complete; GPU rollout synchronization removal unvalidated`.
After it passes, report synchronization removal and batching-regression results
without claiming a Phase 3 speedup. Any such speedup claim requires a separate
comparable pre/post benchmark under the identity constraints above.
