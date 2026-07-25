# Dynamic Forecast- and Cost-Aware (s, S) Policy POC

## Execution State

**Current Phase:** Phase 2 - Expose policy inputs through VecEnv and TorchRL
**Status:** pending
**Next Phase:** Phase 3 - Integrate agent orchestration and the CPU demo
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Goal

Replace the threshold-configured and point-lead-time-only `(s, S)` paths with
one config-selected `dynamic_ss_policy`. Before each decision, one
`PolicyInputProvider` publishes an atomic snapshot containing current demand
forecast moments, lead-time forecast moments, and all five cost tensors. The
dynamic policy and TorchRL observation consume that snapshot, and the simulator
charges its exact cost object for the resulting action.

This is a repository-local proof of concept for agent-orchestrated experiments.
It provides one trusted Python extension point and one maintained CPU demo. It
does not establish a forecasting service, cost database, provider registry,
remote protocol, scheduler, or production lifecycle.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `agent/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/math_appendix.md`
- `plans/dynamic-ss-plan.md`

## Global Constraints

- This plan is authoritative for target-state policy inputs, dynamic costs,
  observation layout, policy configuration, and the treatment-worker contract.
  Required source and documentation reads describe the baseline until their
  owning phase updates them.
- Backward compatibility is not required. Remove `SSPolicyConfig`, threshold
  policy YAMLs, `examples/ss/policy.py`, `ForecastSSPolicy`, the point-only
  `LeadTimeForecaster`, `SimState.lead_time_forecast`, and
  `initial_inventory_source: policy_S` without aliases, migration helpers, or
  compatibility fields.
- Keep inventory, pipeline, actual demand and lead-time realization,
  feasibility, transition order, charged costs, rewards, and KPI accumulation
  in `inventory-lab/src/sim/`. Environment adapters and the assistant must not
  duplicate simulator semantics.
- Add frozen `ForecastMoments`, `CostParameters`, and `PolicyInputs` dataclasses.
  Frozen applies to field assignment; their tensors are trusted-local read-only
  values and are not defensively copied.
- `PolicyInputs` contains exactly `demand_forecast`, `lead_time_forecast`, and
  `costs`. `SimState.policy_inputs` is the policy-visible source of those
  values. Policies do not read samplers, modules, providers, or experiment
  configuration at decision time.
- Add one trusted-local `PolicyInputProvider` protocol with
  `resolve(state: SimState) -> PolicyInputs`. A provider may inspect current
  state and immutable constructor inputs. It must not mutate state, sample
  current or future simulator actuals, or receive a simulator random generator.
  No enforced purity sandbox, separate provider context, provider registry, or
  provider serialization is added.
- A simulator-owned resolver calls the optional provider once per decision,
  validates the complete returned snapshot, and assigns `state.policy_inputs`
  only after every value passes. A failure leaves the prior snapshot and
  physical state unchanged when resolution occurs before an action. A failure
  while resolving a post-transition next observation does not roll back the
  completed transition.
- With no custom provider, the resolver publishes configured pre-projection
  Normal moments from `DemandSampler` and `LeadTimeModule` plus
  `CostModule.default_parameters`.
- Demand moments are `float32` tensors with shape `(B, N_ret, K)`. Lead-time
  moments are `float32` tensors with shape `(B, E)`. All tensors are on the
  simulator device and finite. Demand means and both standard deviations are
  nonnegative; lead-time means are strictly positive. A demand element with
  `mu == 0` requires `sigma == 0`.
- Forecasts are POC approximations on the configured Normal scale before
  clipping, integer projection, or lead-time clamping. Demand forecasts are
  stationary per-period rate moments applied to every demand period spanned by
  lead time. Horizon-indexed forecasts, covariance, correlation, quantiles,
  projection correction, and arbitrary distribution objects are out of scope.
- `CostParameters` contains `holding (N, K)`,
  `lost_sales_penalty (N_ret, K)`, `fixed_order (E,)`,
  `variable_order (E, K)`, and `shipping (E, K)`. Every tensor is finite,
  nonnegative, `float32`, and on the simulator device.
- Cost parameters are unbatched and shared by every parallel row in one rollout
  or vector environment. Require identical `state.time_step` values before
  resolving a snapshot. Per-row costs and asynchronous batch clocks are out of
  scope.
- `CostModule` owns the configured default `CostParameters` and remains the
  cost calculator. Aggregate and detailed calculations receive explicit
  parameters. `transition.step` requires a populated `state.policy_inputs` and
  charges only `state.policy_inputs.costs`; remove the optional zero-reward
  path and `allow_zero_reward`.
- The snapshot observed for action `a_t` is the snapshot charged by transition
  `t`. Low-level rollout resolves immediately before each policy call.
  `InventoryVecEnv.reset` resolves step-zero inputs before observation zero.
  `InventoryVecEnv.step` charges the current inputs and resolves the next
  inputs before the next actionable observation.
- Terminal observations are built before reset and retain the just-charged
  snapshot for diagnostics. Same-step reset observations receive a newly
  resolved step-zero snapshot. Fixed-horizon VecEnv and TorchRL execution
  remains all-or-none.
- `SimState.subset` slices batched forecast moments and preserves the shared
  `CostParameters` object. A physical reset clears `policy_inputs`; the
  resolver must replace it before another policy call or observation.
- Policy inputs are always appended to the existing flat VecEnv/TorchRL
  observation. Do not add observation feature flags, factory inference,
  separate TensorDict keys, a cost encoder, a new actor architecture, or a
  second normalization system.
- The fixed appended feature order is demand `mu`, demand `sigma`, lead-time
  `mu`, lead-time `sigma`, holding, lost-sales penalty, fixed order, variable
  order, and shipping. Flatten tensors in row-major order. Expand shared costs
  across batch rows only during observation construction.
- `run_rollout`, `run_monte_carlo_evaluation`, `InventoryVecEnv`,
  `make_vec_env`, `InventoryTorchRLEnv`, `make_torchrl_env`, and
  policy-evaluation helpers accept one optional `policy_input_provider`.
  TorchRL delegates provider timing to `InventoryVecEnv`.
- Every rollout uses the existing named `demand` and `actual_lead_time` random
  streams so matched treatments retain identical actual processes. Do not add
  policy-input randomness or a new randomness schema.
- Do not persist forecast or cost-parameter trajectories. Existing actual
  lead-time, demand, action, and charged-cost outputs remain unchanged.
- `DynamicSSPolicy` is constructed from `CompiledGraph` only. It may precompute
  topology, primary action identity, retailer incidence, penalty incidence, and
  reusable buffers, but no forecast or cost values.
- The primary action for each node/SKU is the eligible inbound edge with the
  lowest priority rank, using edge tensor index as the tie-break. Only primary
  lines with reachable downstream retailer demand are active.
- Roll downstream demand means upstream along the primary-supply tree by
  addition. Add variances under the POC assumption that downstream retailer
  demand streams are independent. The effective upstream lost-sales penalty is
  the maximum current penalty among reachable downstream retailer/SKU streams.
- For active demand moments `(mu_d, sigma_d)`, primary-edge lead-time moments
  `(mu_l, sigma_l)`, fixed cost `K`, destination holding cost `h`, and effective
  lost-sales penalty `p`, use:

  ```text
  q0 = sqrt(2 * K * mu_d / h)
  alpha_raw = (p * mu_d) / (p * mu_d + h * q0)
  alpha = clamp(alpha_raw, float32_tiny, 1 - float32_epsilon)
  Q = ceil(q0)
  lead_demand_mean = mu_d * mu_l
  lead_demand_variance = mu_l * sigma_d**2 + mu_d**2 * sigma_l**2
  s = ceil(lead_demand_mean + ndtri(alpha) * sqrt(lead_demand_variance))
  S = s + Q
  inventory_position = on_hand + all inbound pipeline
  request = max(S - inventory_position, 0) if inventory_position <= s else 0
  ```

- Validate formula inputs and reject a nonfinite intermediate or output before
  returning actions. For positive-demand active rows, `K`, `h`, and `p` must be
  strictly positive. Clamp `alpha` with `torch.finfo(torch.float32).tiny` and
  `torch.finfo(torch.float32).eps` so `ndtri` never receives zero or one.
- A line with rolled-up `mu_d == 0` has `sigma_d == 0`, `Q == s == S == 0`,
  and emits no request. The reorder boundary is inclusive. Only the primary
  action slot receives an unconstrained nonnegative request; rationing and
  feasibility remain simulator responsibilities.
- Current holding, lost-sales penalty, and fixed-order cost affect the POC
  heuristic. Variable-order and shipping cost are observed and charged but do
  not alter its EOQ calculation because they are constant per-unit terms.
- Replace policy configuration with the exact strict shape:

  ```yaml
  kind: dynamic_ss_policy
  ```

- `build_policy(config, graph)` is the authoritative config-to-policy factory.
  Maintained heuristic experiments use explicit initial inventory; unspecified
  non-supplier entries start at zero.
- Remove `working_capital_proxy` because no single static holding-cost tensor
  represents it under dynamic costs. Retain `inventory_turns` and compute it
  from inventory and demand accumulators without `CostModule`.
- Bump the repository-local treatment worker contract to version 2. Its driver
  returns exactly `policy_input_provider`, `action_metric_mask`, and `metadata`;
  the provider may be `None`. The worker builds the configured policy and does
  not accept a driver-supplied policy.
- Worker validation and manifests retain the canonical driver reference, exact
  strict-JSON treatment parameters, provider activation Boolean, and driver
  metadata. Do not add driver content hashing, a schedule schema, or a provider
  registry.
- CPU validation defines completion. GPU, multi-rank, Slurm, performance
  benchmarking, remote serving, per-environment schedules, schema migration,
  authentication, retries, and production hardening are deferred.
- Do not stage, commit, push, open a pull request, merge, rebase, or modify
  unrelated user work outside the normal `$implement-plan` checkpoint workflow.

## Baseline Validation Commands

Run from the repository root at the recorded pre-phase commit:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest --collect-only -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src tests examples scripts
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q -k experiment_treatment_worker -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m ruff check src tests
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m mypy src
```

## Phase 0 - Establish atomic policy inputs and authoritative costs

**Goal:** The simulator publishes one validated policy-input snapshot and every
charged-cost path uses that snapshot's shared cost parameters.

**Status:** complete

**Depends on:** none

**Scope:**

- Add `ForecastMoments`, `CostParameters`, `PolicyInputs`, and the single
  `PolicyInputProvider` protocol.
- Add the simulator-owned resolver, including configured defaults, complete
  validation, synchronized-clock enforcement, and atomic state assignment.
- Add `SimState.policy_inputs` with the specified subset and reset behavior.
- Make `CostModule.default_parameters` the configured template and require
  explicit parameters in aggregate and detailed cost calculation.
- Route transition charging exclusively through
  `state.policy_inputs.costs`; remove the optional zero-reward transition path.
- Remove `CostModule` from KPI calculation, remove
  `working_capital_proxy`, and retain cost-independent inventory turns.
- Initialize existing rollout and VecEnv state with configured policy inputs so
  all charged paths remain operational before custom providers are forwarded
  in later phases.
- Export the public policy-input and cost contracts from `inventory_lab.sim`.

**Out of scope:**

- Dynamic policy implementation, provider arguments on public factories,
  observation changes, policy-config replacement, and worker changes.

**Required reads:**

- `inventory-lab/src/sim/forecast.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/src/sim/__init__.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/forecast.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/__init__.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/configs/evaluation/*.yaml`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/test_sim_state.py`
- `inventory-lab/tests/unit/test_costs.py`
- `inventory-lab/tests/unit/test_transition.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/fixtures/evaluation_quick.yaml`
- `plans/dynamic-ss-plan.md`

**Implementation order:**

1. Define and export the three frozen value objects and provider protocol.
2. Implement configured snapshot construction, validation, synchronized-clock
   enforcement, and atomic assignment in `sim/policy_inputs.py`.
3. Add `policy_inputs` to state construction, subset, physical reset, and
   initial configured publication.
4. Consolidate configured costs into `CostModule.default_parameters` and pass
   explicit parameters through aggregate and detailed calculations.
5. Require populated policy inputs in transition and remove the zero-reward
   fallback.
6. Decouple inventory turns from costs and remove `working_capital_proxy`
   through KPI, evaluation, reporting, and TorchRL terminal fields.
7. Add focused contract, lifecycle, parity, mandatory-cost, KPI-removal, and
   public-export tests.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab --extra torchrl python -m pytest tests/unit/test_policy_inputs.py tests/unit/test_sim_state.py tests/unit/test_costs.py tests/unit/test_transition.py tests/unit/test_kpi.py tests/unit/test_rollout_forecast.py tests/unit/test_vec_env.py tests/unit/test_torchrl_env.py tests/regression/test_evaluation.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/sim src/envs/vec_env.py src/envs/torchrl_env.py src/config/evaluation.py src/evaluation/monte_carlo.py src/evaluation/reporting.py tests/unit/test_policy_inputs.py tests/unit/test_sim_state.py tests/unit/test_costs.py tests/unit/test_transition.py tests/unit/test_kpi.py tests/unit/test_rollout_forecast.py tests/unit/test_vec_env.py tests/unit/test_torchrl_env.py tests/regression/test_evaluation.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py inventory_lab.sim.forecast inventory_lab.sim.costs inventory_lab.sim.policy_inputs inventory_lab.sim.state inventory_lab.sim.transition inventory_lab.sim.kpi inventory_lab.sim.rollout inventory_lab.envs.vec_env inventory_lab.envs.torchrl_env inventory_lab.config.evaluation inventory_lab.evaluation.monte_carlo inventory_lab.evaluation.reporting
git diff --check -- inventory-lab/src/sim inventory-lab/src/envs/vec_env.py inventory-lab/src/envs/torchrl_env.py inventory-lab/src/config/evaluation.py inventory-lab/src/evaluation/monte_carlo.py inventory-lab/src/evaluation/reporting.py inventory-lab/configs/evaluation inventory-lab/tests/unit inventory-lab/tests/regression/test_evaluation.py inventory-lab/tests/fixtures/evaluation_quick.yaml plans/dynamic-ss-plan.md
```

**Acceptance checks:**

- [ ] Public imports expose `ForecastMoments`, `CostParameters`,
      `PolicyInputs`, and `PolicyInputProvider`.
- [ ] Configured defaults publish demand and lead-time moments for every batch
      row and the configured shared cost object.
- [ ] Invalid provider output raises before `state.policy_inputs` changes.
- [ ] State subset slices forecast rows and retains cost-object identity;
      physical reset clears the snapshot.
- [ ] Aggregate and detailed costs agree and use only explicitly supplied
      parameters.
- [ ] Transition rejects missing policy inputs and has no implicit zero-reward
      path.
- [ ] `working_capital_proxy` is absent from KPI, evaluation, reporting,
      configuration, and TorchRL terminal contracts; inventory turns remain.

**Review focus:**

- Verify atomic snapshot ownership, shared-cost shapes, configured defaults,
  transition cost identity, reset behavior, and absence of competing runtime
  cost tensors.

## Phase 1 - Replace heuristic policy and configuration

**Goal:** Every maintained heuristic experiment runs the graph-only dynamic
policy using current snapshot forecasts and costs, with no threshold or
point-forecast policy path remaining.

**Status:** complete

**Depends on:** Phase 0 - Establish atomic policy inputs and authoritative costs

**Scope:**

- Add optional `policy_input_provider` forwarding to `run_rollout` and
  `run_monte_carlo_evaluation`; resolve immediately before each policy call.
- Use named demand and actual-lead-time generators for every rollout.
- Implement `DynamicSSPolicy(graph)` using the fixed topology, moment rollup,
  formula, numerical validation, and action behavior in Global Constraints.
- Replace the policy config models with strict `DynamicSSPolicyConfig`, add the
  authoritative `build_policy(config, graph)`, and migrate maintained configs.
- Remove `ForecastSSPolicy`, the point-only forecast protocol behavior, static
  `(s, S)` policy code and exports, and their obsolete tests.
- Remove `initial_inventory_source: policy_S` and policy-config arguments from
  initialization. Use explicit maintained values and zero for omitted
  non-supplier entries.
- Update the SS evaluation example to construct the configured policy through
  `build_policy`.
- Preserve matched-treatment actual-process pairing metadata without adding
  policy-input trajectories.

**Out of scope:**

- VecEnv/TorchRL provider forwarding and observation features, treatment-worker
  changes, provider persistence, learned-policy architecture changes, and GPU
  performance work.

**Required reads:**

- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/sim/demand.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- Obsolete forecast-only policy module (read before deletion in this phase).
- `inventory-lab/src/policies/__init__.py`
- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/config/experiment.py`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/examples/ss/evaluate.py`
- Obsolete static policy example module (read before deletion in this phase).

**Expected write surfaces:**

- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/src/policies/forecast_ss.py`
- `inventory-lab/src/policies/__init__.py`
- `inventory-lab/src/policies/factory.py`
- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/config/experiment.py`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/examples/ss/evaluate.py`
- `inventory-lab/examples/ss/policy.py`
- `inventory-lab/configs/policies/*.yaml`
- `inventory-lab/configs/experiments/*.yaml`
- `inventory-lab/configs/simulator/*.yaml`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `inventory-lab/tests/unit/test_forecast_ss_policy.py`
- `inventory-lab/tests/unit/test_ss_policy.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/unit/test_forecast_monte_carlo_api.py`
- `inventory-lab/tests/unit/test_config.py`
- `inventory-lab/tests/unit/test_sim_state.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/performance/test_ts2_structure.py`
- `plans/dynamic-ss-plan.md`

**Implementation order:**

1. Forward one optional provider through rollout and Monte Carlo and invoke the
   Phase 0 resolver immediately before policy execution.
2. Make named actual-process generators unconditional and preserve current
   pairing identifiers in rollout and Monte Carlo metadata.
3. Port the existing primary-edge, topology-rollup, and inventory-position
   helpers into `DynamicSSPolicy`; compute thresholds from current snapshots.
4. Implement the exact numerical guards, zero-demand behavior, inclusive
   boundary, and primary-action placement.
5. Replace policy config and initialization contracts, migrate maintained
   YAMLs, and add `build_policy`.
6. Update the SS example and delete obsolete static and forecast-only policy
   modules, exports, tests, and references.
7. Add formula, topology, cost-sensitivity, provider, randomness, config, and
   scaled-structure coverage.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_dynamic_ss_policy.py tests/unit/test_rollout_forecast.py tests/unit/test_rollout_randomness.py tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_config.py tests/unit/test_sim_state.py tests/regression/test_forecast_monte_carlo_pairing.py tests/regression/test_evaluation.py tests/regression/test_tracking.py tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/sim src/policies src/config src/evaluation/monte_carlo.py src/envs/factory.py examples/ss tests/unit/test_dynamic_ss_policy.py tests/unit/test_rollout_forecast.py tests/unit/test_rollout_randomness.py tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_config.py tests/unit/test_sim_state.py tests/regression/test_forecast_monte_carlo_pairing.py tests/regression/test_evaluation.py tests/regression/test_tracking.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py inventory_lab.sim.policy_inputs inventory_lab.sim.rollout inventory_lab.policies.dynamic_ss inventory_lab.policies.factory inventory_lab.config.policy inventory_lab.config.experiment inventory_lab.config.simulator inventory_lab.evaluation.monte_carlo inventory_lab.envs.factory
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -c "from inventory_lab.config import load_experiment; from inventory_lab.envs import load_experiment_components; from inventory_lab.policies import build_policy; c = load_experiment('configs/experiments/baseline_experiment.yaml'); x = load_experiment_components(c); print(type(build_policy(c.policy, x.graph)).__name__)"
git diff --check -- inventory-lab/src inventory-lab/examples/ss inventory-lab/configs inventory-lab/tests plans/dynamic-ss-plan.md
```

**Acceptance checks:**

- [ ] Hand-computed `q0`, `alpha`, `Q`, `s`, and `S` match the documented
      formula.
- [ ] Inventory position includes on-hand plus every inbound pipeline bucket;
      equality with `s` orders up to `S`, values above `s` order zero, and only
      the primary action slot is populated.
- [ ] Extreme finite inputs produce finite actions or raise before returning;
      `ndtri` never receives zero or one.
- [ ] Changes to `K`, `h`, and `p` alter controlled actions; variable-order and
      shipping changes leave actions unchanged but alter charged costs.
- [ ] Matched treatments reproduce identical actual demand and lead-time
      trajectories under unconditional named streams.
- [ ] Every maintained heuristic experiment loads `kind: dynamic_ss_policy`,
      uses explicit initialization, and builds `DynamicSSPolicy`.
- [ ] No source or runtime reference to `SSPolicyConfig`, `SSPolicy`,
      `ForecastSSPolicy`, point-only `lead_time_forecast`, or `policy_S`
      remains.

**Review focus:**

- Verify formula fidelity, topology incidence, numerical safety, state-only
  policy inputs, complete incompatible-contract removal, and paired randomness.

## Phase 2 - Expose policy inputs through VecEnv and TorchRL

**Goal:** VecEnv and TorchRL actors always observe the complete snapshot that
governs their next action and reward.

**Status:** pending

**Depends on:** Phase 1 - Replace heuristic policy and configuration

**Scope:**

- Add the optional provider to `InventoryVecEnv`, `make_vec_env`,
  `InventoryTorchRLEnv`, `make_torchrl_env`, policy-evaluation helpers, and the
  learned-policy simulator adapter.
- Resolve step-zero inputs before reset observations and next-step inputs before
  every nonterminal actionable observation.
- Preserve the charged snapshot in terminal diagnostics, then clear, reset, and
  resolve a new step-zero snapshot for same-step autoreset.
- Always append the fixed policy-input feature sequence to flat observations
  and update observation dimensions, TorchRL specs, actor input size, and
  bundle metadata.
- Keep existing running observation normalization and flat actor architecture.
- Update the MLP training/evaluation example paths for the new mandatory
  observation dimension.

**Out of scope:**

- Feature flags, separate TensorDict keys, cost-specific encoders,
  per-environment costs, provider YAML schemas, checkpoint compatibility, and
  GPU performance claims.

**Required reads:**

- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/training/policy_adapters.py`
- `inventory-lab/src/evaluation/runner.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/evaluate.py`

**Expected write surfaces:**

- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/training/policy_adapters.py`
- `inventory-lab/src/evaluation/runner.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `inventory-lab/tests/unit/test_observations.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_ppo.py`
- `plans/dynamic-ss-plan.md`

**Implementation order:**

1. Extend observation dimension and construction with the mandatory fixed-order
   policy-input features.
2. Add provider ownership and exact reset/step resolver timing to VecEnv.
3. Forward the provider through both environment factories, the direct TorchRL
   constructor, learned-policy evaluation, and the simulator policy adapter.
4. Update TorchRL specs, actor construction, training observation config, and
   bundle serialization for the new observation dimension.
5. Add observation slice, timing, terminal/reset, factory, spec, model, and
   short PPO coverage.
6. Add one end-to-end assertion that a provider snapshot appears in the
   actionable observation, drives the dynamic action, and supplies the costs
   charged for that action.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab --extra torchrl python -m pytest tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_env_factory.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py tests/unit/test_torchrl_native_mlp_ppo.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/envs src/training/policy_adapters.py src/evaluation/runner.py examples/mlp tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_env_factory.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py tests/unit/test_torchrl_native_mlp_ppo.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py inventory_lab.envs.observations inventory_lab.envs.vec_env inventory_lab.envs.factory inventory_lab.envs.torchrl_env inventory_lab.training.policy_adapters inventory_lab.evaluation.runner
git diff --check -- inventory-lab/src/envs inventory-lab/src/training inventory-lab/src/evaluation/runner.py inventory-lab/examples/mlp inventory-lab/tests/unit plans/dynamic-ss-plan.md
```

**Acceptance checks:**

- [ ] Observation dimensions and slices match the documented order and exact
      tensor sizes for baseline, TS1, and TS2 graphs.
- [ ] Reset observation zero contains the provider's step-zero snapshot.
- [ ] Action `a_t` is charged against the same cost parameters visible in
      observation `t`.
- [ ] A nonterminal next observation contains the step-`t+1` snapshot.
- [ ] Terminal diagnostics retain the charged snapshot and same-step reset
      returns newly resolved step-zero inputs.
- [ ] TorchRL specs, running normalization, actor input size, bundle metadata,
      and one short PPO update pass with mandatory policy inputs.
- [ ] The end-to-end test ties one provider snapshot to observation features,
      dynamic-policy action, and charged cost without adapter-owned semantics.

**Review focus:**

- Verify action/observation/reward timing, feature order, terminal/reset
  lifecycle, TorchRL spec integrity, and absence of duplicated simulator logic.

## Phase 3 - Integrate agent orchestration and the CPU demo

**Goal:** The repository-local treatment worker executes a configured dynamic
policy with one custom snapshot provider and produces reproducible CPU evidence.

**Status:** pending

**Depends on:** Phase 2 - Expose policy inputs through VecEnv and TorchRL

**Scope:**

- Bump the worker contract to version 2 and replace the version-1 driver result
  with `policy_input_provider`, `action_metric_mask`, and `metadata`.
- Build the configured dynamic policy inside the worker and forward the
  provider and action metric mask to Monte Carlo evaluation.
- Persist provider activation, canonical driver reference, exact parameters,
  and metadata in validate-only output and run manifests.
- Add a maintained, copyable treatment driver that reuses configured defaults
  while applying time-indexed demand moments, lead-time moments, and a shared
  cost schedule.
- Add one bounded real CPU subprocess treatment proving provider activation,
  changed policy-sensitive ordering metrics, changed charged costs, and
  identical actual-process provenance.
- Update worker, workflow, package, example, repository, and mathematical
  documentation with the implemented POC contract and explicit deferrals.

**Out of scope:**

- Driver hashing, provider or schedule serialization, a schedule schema,
  forecast/cost trajectories, remote execution, model serving, stochastic
  provider streams, retries, dashboards, and GPU claims.

**Required reads:**

- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/tests/test_experiment_treatment_worker.py`
- `inventory-lab/tests/regression/test_agent_treatment_worker.py`
- `inventory-lab/tests/regression/test_installed_agent_orchestration.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/README.md`
- `inventory-lab/examples/README.md`
- `README.md`
- `docs/math_appendix.md`

**Expected write surfaces:**

- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/tests/test_experiment_treatment_worker.py`
- `inventory-lab/examples/ss/dynamic_policy_inputs_driver.py`
- `inventory-lab/tests/regression/test_agent_treatment_worker.py`
- `inventory-lab/tests/regression/test_installed_agent_orchestration.py`
- `inventory-lab/README.md`
- `inventory-lab/examples/README.md`
- `inventory-lab/examples/ss/README.md`
- `README.md`
- `docs/math_appendix.md`
- `plans/dynamic-ss-plan.md`

**Implementation order:**

1. Replace the worker driver mapping, validation payload, runtime metadata, and
   forwarding with the version-2 single-provider contract.
2. Build the configured policy through `build_policy`; reject missing, extra,
   or driver-supplied policy fields.
3. Add the maintained driver with explicit schedule parameters and configured
   fallback construction for unchanged snapshot fields.
4. Add focused worker tests and one real bounded CPU subprocess treatment.
5. Reconcile the workflow skill, worker contract, mathematical appendix, and
   repository/package/example documentation.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q -k experiment_treatment_worker -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/regression/test_agent_treatment_worker.py tests/regression/test_installed_agent_orchestration.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m ruff check src tests
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m mypy src
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check examples/ss/dynamic_policy_inputs_driver.py tests/regression/test_agent_treatment_worker.py tests/regression/test_installed_agent_orchestration.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check -- agent inventory-lab README.md docs plans/dynamic-ss-plan.md
```

**Acceptance checks:**

- [ ] Version-2 validation accepts exactly one optional provider, one optional
      Boolean action mask, and strict-JSON metadata, with no driver policy.
- [ ] The worker builds `DynamicSSPolicy` from resolved experiment config and
      graph and forwards the provider without sampling actuals.
- [ ] Validate-only output and the run manifest contain the same canonical
      driver reference, exact parameters, provider activation, and metadata.
- [ ] The maintained driver can vary one snapshot field while reusing
      configured defaults for the others.
- [ ] The real CPU treatment changes declared ordering metrics and charged
      costs while matched treatments retain identical named actual demand and
      lead-time provenance.
- [ ] Documentation agrees on shapes, feature order, timing, formula,
      configuration, initialization, worker schema, and POC limitations.

**Review focus:**

- Verify configured-policy authority, exact worker schema, provider forwarding,
  paired evidence, executable demo quality, and documentation consistency.

## Final Validation Commands

Run from the repository root after every phase is complete:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src tests examples scripts
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m ruff check src tests
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m mypy src
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab --extra torchrl python -m pytest tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_env_factory.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py tests/unit/test_torchrl_native_mlp_ppo.py tests/regression/test_agent_treatment_worker.py tests/regression/test_installed_agent_orchestration.py tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py -q -p no:cacheprovider
git diff --check
```
