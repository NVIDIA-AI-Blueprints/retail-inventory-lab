# Inventory Lab Correctness, Simplicity, and GPU Review Fixes

## Goal

Resolve the actionable review findings without changing simulator semantics.
Restore GPU-oriented Monte Carlo batching first, remove configured-path CUDA
synchronization end to end, then complete the independent correctness and
simplification fixes.

## Execution State

**Current Phase:** Phase 4 - Remove the inert action-mask observation surface
**Status:** pending
**Next Phase:** Phase 5 - Isolate decision-context treatment components
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `agent/AGENTS.md`
- `docs/math_appendix.md`
- `docs/config_schema.md`
- `inventory-lab/tests/README.md`
- `plans/inventory-lab-code-review-fixes.md`

## Global Constraints

- `inventory-lab/src/sim/` remains the source of truth for physical state,
  actual demand and lead times, transitions, feasibility, charged costs,
  rewards, and KPIs.
- Preserve the hidden edge/SKU/realized-lead-time pipeline. The policy interface
  remains a POMDP observation containing destination/SKU pipeline totals and
  forecast moments, never realized future arrival buckets.
- Do not add arrival/cohort/overdue ledgers, order matching, belief estimation,
  recurrence, or a policy-visible actual arrival date.
- Scenario values alone own charged costs. Policy-visible costs affect decisions
  only.
- Storage capacity is unsupported; remove it without adding overflow semantics.
- Remove the all-ones action-mask observation. Eligibility stays in the flat
  action set. Reject bundle schema version 2 after the version-3 cutover; add no
  migration or compatibility reader.
- Treatment code receives independently loaded components, never the objects
  used for construction, simulation, charging, or metadata.
- Every evaluation episode retains one explicit unique seed as immutable
  identity. Exact replay requires identical ordered seeds, local batch size,
  world size/rank assignment, device class, policy RNG configuration, and pinned
  PyTorch/CUDA runtime.
- Each rollout group uses one device-local generator for each named `demand` and
  `actual_lead_time` stream. No episode seed is silently discarded.
- Derive the rollout-group seed by SHA-256 over compact canonical JSON containing
  exactly `contract_version`, `rollout_batch_size`, and `episode_seeds`, using
  `sort_keys=True`, `separators=(",", ":")`, and UTF-8. Interpret the first eight
  digest bytes as little-endian unsigned data and mask to 63 bits. Reject empty
  seed lists, batch sizes below one, and batch sizes greater than seed count.
- Randomness contract version 4 makes no batch-size-, rank-count-, cross-device-,
  cross-runtime-, or stochastic-policy invariance promise.
- Keep sampling batched on device. Do not loop over episode generators,
  pre-sample full horizons, or allocate randomness for all evaluation episodes.
- Monte Carlo groups call `run_rollout()` with
  `num_envs == num_episodes == active_group_size`. Direct multi-cycle rollouts
  retain fixed allocated batch size; surplus final-cycle rows may consume RNG
  draws but never produce episode records. This is part of fixed-topology replay.
- Configured policy inputs are trusted scenario-module outputs. External provider
  outputs remain completely validated. A resolver-owned, non-observation origin
  marker distinguishes `configured_trusted` and `external_validated`; provider
  markers are ignored. Built-in policies may skip repeated numeric guards only
  for resolver-published `configured_trusted` snapshots.
- Add no dependency, compatibility alias, fallback loader, generated result
  artifact, or unrelated refactor.
- CPU validation and review define implementation completion. CUDA validation is
  a separate deferred gate and cannot be claimed on CPU-only hardware.

## Baseline Validation Commands

Run from the repository root before Phase 0:

```bash
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -q -p no:cacheprovider
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest -q -p no:cacheprovider
```

## Phase 0 - Restore GPU-first batched Monte Carlo execution

**Goal:** Monte Carlo evaluation fills device-local batches up to
`local_num_envs`, preserves exact fixed-topology replay, and has a reproducible
CUDA scaling benchmark.

**Status:** complete

**Depends on:** none

**Scope:**

- Replace singleton evaluation planning with consecutive bounded local groups.
- Implement the exact version-4 group-seed encoding and derive the two named
  stream seeds from it.
- Preserve one device-local generator per stream, tensorized transition sampling,
  fixed lead-time behavior, and direct multi-cycle auto-reset.
- Set `RANDOMNESS_CONTRACT_VERSION = 4` and
  `RANDOMNESS_SCOPE = "fixed_execution_topology"`.
- Preserve round-robin sharding and authoritative merged episode order.
- Record group/stream seeds, rank/world size, batch row/cycle/size per episode;
  record rank-local batch-size lists and their maximum in evaluation metadata.
- Add a CUDA scaling regression using maintained TS1 fixtures, deterministic
  dynamic `(s, S)`, 32 episodes, 64 steps, no trajectories, and batch sizes 1,
  8, and 32. Warm once, then time five runs with CUDA events or explicit
  synchronization bracketing only evaluation. Report median environment-steps
  per second, speedup versus 1, and peak allocated CUDA memory for every size.

**Out of scope:**

- Counter-based/per-episode RNG, distribution changes, topology-independent
  replay, full-horizon pre-sampling, training optimization, or multi-GPU tests.

**Required reads:**

- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/sim/demand.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/unit/test_forecast_monte_carlo_api.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_distributed.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`

**Expected write surfaces:**

- `docs/config_schema.md`
- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/unit/test_forecast_monte_carlo_api.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_distributed.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/README.md`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Implement and test canonical group-seed derivation, order/batch sensitivity,
   malformed inputs, and stability.
2. Update rollout generators, documentation, and metadata.
3. Replace singleton planning with groups whose allocated size equals active
   episode count.
4. Update replay, CRN, sharding, partial-group, multi-cycle, and metadata tests.
5. Add the synchronized CUDA TS1 scaling and peak-memory benchmark.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_rollout_randomness.py tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_warmup_metrics.py tests/regression/test_evaluation.py tests/regression/test_distributed.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -m "not gpu and not slow" -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/sim/randomness.py src/sim/rollout.py src/evaluation/monte_carlo.py tests/unit/test_rollout_randomness.py tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_warmup_metrics.py tests/regression/test_evaluation.py tests/regression/test_distributed.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Four episodes with `local_num_envs=4` execute as one group of size four.
- [ ] Same-topology runs reproduce records and trajectories exactly.
- [ ] Matched treatments with identical topology share actual trajectories.
- [ ] Sharding/merge preserves identity order without cross-world-size scientific
      equality assertions.
- [ ] Non-divisible evaluation creates one smaller final group and no extra rows.
- [ ] Direct `run_rollout(num_envs=4, num_episodes=10)` replays exactly and
      documents surplus final-cycle RNG consumption.
- [ ] No per-episode generator loop or full-horizon/all-episode random tensor is
      introduced.
- [ ] Version-4 seed and placement metadata match the exact contract.
- [ ] The CUDA benchmark uses synchronized timing, reports throughput and peak
      memory, and skips without CUDA.

**Review focus:**

- GPU occupancy, seed encoding, fixed-topology replay, partial-cycle truth, and
  benchmark validity.

## Phase 1 - Remove configured-path CUDA synchronization

**Goal:** A warmed configured-input resolver plus built-in dynamic `(s, S)`
policy call performs no tensor-to-Python extraction, device-to-host copy, or
explicit CUDA synchronization.

**Status:** complete

**Depends on:** Phase 0 - Restore GPU-first batched Monte Carlo execution

**Scope:**

- Publish configured inputs as resolver-owned `configured_trusted` snapshots
  without repeated numeric validation or synchronized-time extraction.
- Fully validate provider candidates, ignore provider origin markers, and publish
  `external_validated` only after success.
- Keep origin internal: it is not observed, serialized, or scientific metadata.
- Remove duplicate generic validation from `DynamicSSPolicy`; skip repeated
  state/input/output CUDA guards only for `configured_trusted`. Preserve
  policy-specific failures for `external_validated`.
- Preserve prior-snapshot atomicity for contract-compliant provider failures and
  make no rollback claim for arbitrary provider mutation.
- Profile warmed resolver-plus-`DynamicSSPolicy` and resolver-only MLP/default
  ranges; fail named ranges on synchronize or device-to-host memcpy events.

**Out of scope:**

- Weakening provider validation, caching providers, sandboxing provider code,
  changing `(s, S)` math/actions, or removing first-boundary validation.

**Required reads:**

- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `docs/math_appendix.md`
- `inventory-lab/README.md`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Add resolver-owned origin representation excluded from observations and
   persistence.
2. Split trusted configured construction from validated external resolution.
3. Make `DynamicSSPolicy` trust only resolver-published configured snapshots.
4. Test origin spoofing, malformed providers, publication atomicity, output
   parity, and absence of scalar extraction.
5. Add both warmed end-to-end CUDA profiler regressions.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_policy_inputs.py tests/unit/test_rollout_forecast.py tests/unit/test_dynamic_ss_policy.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -m "not gpu and not slow" -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/sim/policy_inputs.py src/sim/state.py src/policies/dynamic_ss.py tests/unit/test_policy_inputs.py tests/unit/test_rollout_forecast.py tests/unit/test_dynamic_ss_policy.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Configured snapshots publish without per-step validation or scalar reads.
- [ ] Provider-supplied origin cannot select the trusted path.
- [ ] Providers receive generic validation and dynamic-policy-specific invalid
      inputs still fail before actions are emitted.
- [ ] Contract-compliant provider failure preserves the prior snapshot.
- [ ] Configured `DynamicSSPolicy` output remains tensor-identical.
- [ ] Both warmed profiler ranges contain no synchronization or D2H memcpy.
- [ ] CUDA profiler tests skip rather than pass without CUDA.

**Review focus:**

- Origin authority, provider correctness, output parity, and complete hot-path
  synchronization proof.

## Phase 2 - Formalize the policy-facing POMDP contract

**Goal:** Documentation and tests distinguish hidden Markov simulator state from
the partial policy observation without changing observation values.

**Status:** complete

**Depends on:** Phase 1 - Remove configured-path CUDA synchronization

**Scope:**

- Define hidden physical Markov state separately from KPI accumulators and define
  flat policy input as an observation function.
- Document aggregation over inbound edges/realized buckets and hidden future
  buckets versus visible forecast moments.
- Test equal observations with unequal next-period arrivals.
- Correct charged-cost documentation to actual scenario parameters.

**Out of scope:**

- Observation layout/dimension changes, Markovization, new forecast features, or
  stochastic/transition changes.

**Required reads:**

- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/tests/unit/test_observations.py`
- `inventory-lab/README.md`
- `docs/README.md`

**Expected write surfaces:**

- `docs/math_appendix.md`
- `docs/README.md`
- `inventory-lab/README.md`
- `inventory-lab/tests/unit/test_observations.py`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Define state, accumulators, and observation function.
2. Document hidden actual buckets and visible forecasts.
3. Correct cost wording and documentation indexes.
4. Add observation-aliasing and next-arrival regression coverage.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_observations.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check tests/unit/test_observations.py
git diff --check
```

**Acceptance checks:**

- [x] Realized-bucket pipeline is hidden state; destination/SKU total is partial
      observation.
- [x] Documentation labels the interface a POMDP with no future-arrival leak.
- [x] Charged costs remain actual scenario costs.
- [x] Equal observations with unequal next arrivals are tested.
- [x] Observation layout and dimension are unchanged.

**Review focus:**

- Information timing, state/observation consistency, and cost ownership.

## Phase 3 - Remove unsupported storage-capacity semantics

**Goal:** No public model, graph field, rationing branch, documentation, or test
claims destination storage capacity support.

**Status:** complete

**Depends on:** Phase 2 - Formalize the policy-facing POMDP contract

**Scope:**

- Remove storage config, graph fields/flags, compilation, rationing, and tests.
- Remove its constraint and renumber supplier `X1`, edge bounds `X2`, pools `X3`,
  and nonnegativity `X4` consistently.

**Out of scope:**

- Overflow semantics, changes to supported constraints, or removal of the future
  network model.

**Required reads:**

- `inventory-lab/src/graph/types.py`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/config/network.py`
- `inventory-lab/src/sim/rationing.py`
- `inventory-lab/tests/property/test_invariants.py`

**Expected write surfaces:**

- `docs/math_appendix.md`
- `inventory-lab/src/config/network.py`
- `inventory-lab/src/graph/types.py`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/sim/rationing.py`
- `inventory-lab/tests/property/test_invariants.py`
- `inventory-lab/tests/README.md`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Remove config and graph representation.
2. Remove initialization and inactive rationing.
3. Delete storage tests and renumber constraints.
4. Search source, tests, examples, assistant, and docs for obsolete terms.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_graph_compiler.py tests/unit/test_config.py tests/property/test_invariants.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/network.py src/graph src/sim/rationing.py tests/property/test_invariants.py
bash -c 'rg -ni "storage[_ -]?capacity|node_storage_cap|has_finite_storage_cap" inventory-lab/src inventory-lab/tests inventory-lab/examples agent docs; code=$?; test "$code" -eq 1'
git diff --check
```

**Acceptance checks:**

- [x] Obsolete-symbol search returns status 1 with no matches.
- [x] Supported constraints retain behavior and consistent `X1`-`X4` labels.
- [x] No overflow semantics are introduced.

**Review focus:**

- Complete removal without weakening supported feasibility.

## Phase 4 - Remove the inert action-mask observation surface

**Goal:** Policy observations and native MLP bundles no longer carry the
optional all-ones action mask.

**Status:** pending

**Depends on:** Phase 3 - Remove unsupported storage-capacity semantics

**Scope:**

- Remove `include_action_mask`, mask dimensions/buffers/concatenation, maintained
  YAML/RunSpec fields, serialization, and mask-specific tests.
- Set native bundle schema to 3 and reject version 2.
- Preserve action eligibility, ordering, decoding, and tensor dimensions.

**Out of scope:**

- Dynamic masks, padding, action-contract changes, migration, or compatibility.

**Required reads:**

- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/tests/unit/test_observations.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `agent/src/reference_run_specs/baseline_mlp_train.json`
- `agent/tests/test_reference_run_specs.py`

**Expected write surfaces:**

- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/examples/configs/policies/mlp_cpu_smoke.yaml`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/tests/unit/test_config.py`
- `inventory-lab/tests/unit/test_observations.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `agent/src/reference_run_specs/baseline_mlp_train.json`
- `agent/tests/test_reference_run_specs.py`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Remove configuration and dimension fields.
2. Remove VecEnv buffers and observation branches.
3. Remove maintained config and RunSpec fields.
4. Remove bundle serialization and increment schema.
5. Test ordinary strict-extra-field and version-2 bundle rejection; do not build
   forbidden names from fragments solely to satisfy a search gate.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_torchrl_native_mlp_model.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/policy.py src/envs examples/mlp tests/unit/test_config.py tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_torchrl_native_mlp_model.py
uv run --directory agent python -m pytest -q -p no:cacheprovider -k reference_run_specs
git diff --check
```

**Acceptance checks:**

- [ ] Strict unknown-field rejection needs no test-only string fragmentation.
- [ ] Observations contain only informative features.
- [ ] Version-3 bundles round-trip; version-2 bundles fail.
- [ ] Action eligibility, ordering, and dimensions are unchanged.

**Review focus:**

- Clean cutover without action-semantic or schema-strictness regression.

## Phase 5 - Isolate decision-context treatment components

**Goal:** Treatment drivers cannot mutate components used for policy,
simulation, charged costs, or metadata.

**Status:** pending

**Depends on:** Phase 4 - Remove the inert action-mask observation surface

**Scope:**

- Retain the first component load exclusively for execution.
- Load a second set from the identical frozen reference/root/device only for
  decision-context treatment construction.
- Validate returned metric masks against the execution graph.
- Test malicious graph and actual-cost mutation.
- Document isolation versus simulator truth and trusted-local limitations.

**Out of scope:**

- Sandboxing, authentication, plugins, new treatment APIs, scheduling, provider
  output changes, or receipt schema changes.

**Required reads:**

- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/tests/test_experiment_treatment_worker.py`
- `inventory-lab/examples/ss/dynamic_policy_inputs_driver.py`

**Expected write surfaces:**

- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/tests/test_experiment_treatment_worker.py`
- `plans/inventory-lab-code-review-fixes.md` phase bookkeeping

**Implementation order:**

1. Name and retain execution components.
2. Load isolated components only for the decision-context factory.
3. Validate treatment output against execution components and use execution
   components thereafter.
4. Add identity/mutation tests and document trusted-code limits.

**Validation commands:**

```bash
uv run --directory agent python -m pytest -q -p no:cacheprovider -k treatment_worker
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
git diff --check
```

**Acceptance checks:**

- [ ] No-treatment loads once; decision-context loads two distinct sets from the
      same identity/device.
- [ ] Treatment mutation cannot change execution graph or charged costs.
- [ ] Scheduled treatment behavior remains unchanged.
- [ ] Documentation makes no arbitrary-side-effect sandboxing claim.

**Review focus:**

- Aliasing, immutable scenario identity, mask validation, and receipts.

## Final Validation Commands

Run from the repository root after all phases pass review and repair:

```bash
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -q -p no:cacheprovider
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest -q -p no:cacheprovider
bash -c 'rg -ni "storage[_ -]?capacity|node_storage_cap|has_finite_storage_cap" inventory-lab/src inventory-lab/tests inventory-lab/examples agent docs; code=$?; test "$code" -eq 1'
git diff --check
```

## Deferred GPU Validation

Eligible only after all CPU phases, final CPU validation, and repository-wide
review pass, with the reviewed source commit checked out and no later product
changes. Run through `$validate-single-gpu-runtime` on exactly one visible GPU.
This gate is outside the CPU definition of done.

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))"
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -m "gpu and not slow" -q -p no:cacheprovider
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py::TestLargeScale::test_large_rollout -q -p no:cacheprovider
```

The gate passes only when both warmed profiler ranges report no product-range
synchronization or D2H copy; the TS1 benchmark reports batches 1, 8, and 32,
synchronized five-run medians, peak memory, monotonic throughput, and at least
1.25x speedup at 32 versus 1; and the 4096-environment rollout completes.
Missing CUDA leaves the gate unrun. Until it passes, report
`CPU implementation complete; GPU acceleration unvalidated`.
