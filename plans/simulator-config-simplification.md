# Simulator and Configuration Simplification

## Execution State

**Current Phase:** Phase 0 - Enforce the minimal compiled-graph contract
**Status:** pending
**Next Phase:** Phase 1 - Centralize executable numeric validation
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Goal

Make simulator truth, policy construction, evaluation identity, and persisted
artifacts explicit and fail-closed without retaining compatibility with the
superseded implementation. Remove ignored configuration, consolidate validated
value objects, bind results to resolved execution tensors, and delete
copying-only or speculative APIs while preserving simulator ownership.

Phases are independently reviewable tracks. Dependencies are declared only
where a phase consumes an earlier contract; numeric order alone is not an
architectural dependency.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `agent/AGENTS.md` when a phase writes under `agent/`
- `docs/config_schema.md`
- `docs/math_appendix.md`
- `plans/simulator-config-simplification.md`

## Global Constraints

- `inventory-lab/src/sim/` solely owns physical state, actual demand and
  lead times, transition order, feasibility, charged costs, rewards, and KPIs.
- Scenario bundles own simulator truth. Runtime, policy, protocol, tracking,
  output, treatment, and orchestration inputs remain separate; do not restore
  a composite Inventory Lab experiment document.
- This is a clean cutover. Reject obsolete schemas, fields, names, and APIs;
  add no aliases, converters, fallbacks, shims, or dual reads/writes.
- The compiled-graph CSVs accept exactly these ordered headers:
  - `compiled_graphs.csv`: `compiled_graph_id,graph_name`
  - `compiled_nodes.csv`: `compiled_graph_id,node_id,node_type`
  - `compiled_edges.csv`: `compiled_graph_id,edge_id,lane_id,from_node_id,to_node_id,lane_type,cost_per_unit,cost_per_shipment,min_ship_qty,max_ship_qty,priority_rank`
  - `compiled_edge_skus.csv`: `compiled_graph_id,edge_id,sku_id,cost_per_unit`
  - `compiled_capacity_constraints.csv`: `compiled_graph_id,capacity_constraint_id,capacity_pool_id,bucket_start_ts,bucket_end_ts,capacity_value`
  - `compiled_capacity_constraint_members.csv`: `compiled_graph_id,capacity_constraint_id,member_type,member_id,coefficient`
- Edge/SKU row presence is the sole eligibility declaration. Per-SKU lead
  times, status flags, and shipment bounds are unsupported. Edge bounds apply
  uniformly across eligible SKUs.
- Capacity membership is time-invariant. Every bucket in a pool repeats the
  same non-empty set of `LANE` members and identical positive coefficients.
  `NODE` and every other member type are invalid.
- Blank `max_ship_qty` alone represents positive infinity. Every other
  executable graph number must satisfy its sign rule and remain finite in
  float32.
- Stochastic actual lead time requires authored `clamp_max`. Baseline support
  is deliberately `[1, 11]`, with 11 authored as
  `ceil(5 + 4 * 1.5)`; this changes trajectories and pipeline depth from 5
  to 11. TS1 remains `[1, 95]`.
- Preserve dynamic `(s, S)`, simulator feasibility, infinite-source supplier
  behavior, stockout/service definitions, randomness contract version 4,
  named streams, ordering, group seeds, fixed-topology replay, and partial
  final cycles.
- Evaluation selectors are `lost_sales_units` and `lost_sales_cost`;
  exact selector `lost_sales` is invalid.
- Runtime horizon controls termination only. Policy time normalization uses
  required positive `ObservationConstructionConfig.time_scale_steps`, which
  is persisted and need not equal an evaluation horizon.
- Frozen `ObservationConstructionConfig` and `ActionConfig` are the
  authoritative value objects for maintained neural-policy observation
  construction and raw-action decoding. Native MLP bundle schema 4 is the only
  supported MLP bundle version; schema 3 is rejected.
- Raw neural actions use
  `torch._assert_async(torch.isfinite(raw_actions).all(), ...)` before
  transformation. The pinned PyTorch exposes this device-resident primitive;
  add no host synchronization.
- Execution identity uses SHA-256 schema 1 and Phase 4's exact frame. Device
  identity is excluded; resolved tensor content is included outside rollout.
- Trajectory schema 2 uses `actions` for pre-feasibility requests and
  `realized_inbound_shipments_by_node_sku` for post-feasibility destination
  receipts. Never write `actions_by_node_sku`.
- KPI subsetting is copy removal, not a speedup claim.
- Add no dependencies and do not edit generated outputs, caches,
  `inventory-lab/build/`, or local workspace artifacts.
- CPU validation and fresh review define completion. CUDA is deferred and
  cannot be inferred from CPU results.

## Baseline Validation Commands

Run from the repository root before Phase 0:

```bash
uv lock --check
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m ruff check agent
uv run --directory agent python -m mypy --config-file pyproject.toml
uv run --package inventory-lab-assistant python -m pytest agent -q -p no:cacheprovider
git diff --check
```

## Phase 0 - Enforce the minimal compiled-graph contract

**Goal:** Packaged and workspace graphs compile only from the exact consumed
CSV schema and reject malformed or ignored truth before tensor allocation.

**Status:** pending

**Depends on:** none

**Scope:**

- Rewrite baseline and TS1 CSVs to the exact headers above while preserving
  all currently executed tensor values.
- Remove the ignored baseline per-SKU minimum; eligibility is row presence.
- Require one metadata row and one nonblank graph ID across all files; reject
  missing, extra, reordered, or duplicate headers.
- Reject duplicate or unknown node, edge, lane, SKU, constraint, pool, bucket,
  member, and edge/SKU identities and relations.
- Require each edge to expose at least one eligible SKU.
- Validate positive integer priority; nonnegative float32 costs/bounds;
  `min_ship_qty <= max_ship_qty`; common gap-free calendars; positive
  capacities; and identical member sets/coefficients across pool buckets.
- Recompute both packaged scenario digests and update only digest fields in
  assistant reference RunSpecs.

**Out of scope:**

- Per-SKU bounds, time-varying membership, new authoring formats, changed
  rationing, or changed valid runtime tensors.

**Required reads:**

- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/graph/types.py`
- `inventory-lab/src/sim/rationing.py`
- `inventory-lab/src/scenarios/baseline/graph/`
- `inventory-lab/src/scenarios/ts1/graph/`
- `inventory-lab/tests/unit/test_graph_compiler.py`
- `inventory-lab/tests/property/test_invariants.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `agent/src/reference_run_specs/baseline_mlp_train.json`
- `agent/src/reference_run_specs/ts1_dynamic_ss_evaluate.json`

**Expected write surfaces:**

- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/scenarios/baseline/graph/*.csv`
- `inventory-lab/src/scenarios/ts1/graph/*.csv`
- `inventory-lab/tests/unit/test_graph_compiler.py`
- `inventory-lab/tests/property/test_invariants.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `agent/src/reference_run_specs/baseline_mlp_train.json`
- `agent/src/reference_run_specs/ts1_dynamic_ss_evaluate.json`
- `agent/tests/test_reference_run_specs.py`
- `docs/config_schema.md`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Capture baseline and TS1 scalar, mapping, and tensor expectations.
2. Validate exact headers and rows before maps or tensors are built.
3. Rewrite packaged CSVs and validate relations, numbers, calendars, and
   membership.
4. Add malformed temporary-bundle regressions for every rejected contract.
5. Prove runtime tensors unchanged, then update only RunSpec digests.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_graph_compiler.py tests/property/test_invariants.py tests/performance/test_ts1_structure.py -m "not gpu and not slow" -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m pytest agent -q -k reference_run_specs -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/graph/compiler.py tests/unit/test_graph_compiler.py tests/property/test_invariants.py tests/performance/test_ts1_structure.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Exact headers pass and any missing, extra, reordered, or duplicate header
      fails before allocation.
- [ ] Unsupported edge/SKU fields and member types cannot be authored.
- [ ] Inconsistent member sets or coefficients identify pool, constraint, lane,
      and value in the error.
- [ ] Invalid numbers and bounds fail; blank maximum remains infinity.
- [ ] Baseline and TS1 executed tensor values match the pre-phase baseline.
- [ ] Both RunSpecs match `load_scenario()` with no non-digest changes.

**Review focus:**

- Exact schema, ignored-truth removal, capacity fidelity, unchanged runtime
  semantics, and digest-only RunSpec edits.

## Phase 1 - Centralize executable numeric validation

**Goal:** Demand, cost, lead-time, and supplier models share one float32
execution boundary and fail before component allocation.

**Status:** pending

**Depends on:** none

**Scope:**

- Add one private config helper for finite float32 narrowing and reuse it in
  demand, cost, lead-time, and supplier models.
- Reject NaN, infinities, float32 overflow, and positive underflow where a
  value must remain positive; preserve every sign rule.
- Retain `DemandSampler` checks for graph-derived empty slots and sigma zero
  where resolved mean is zero.
- Keep only graph/config combination checks in `CostModule`.

**Out of scope:**

- Distribution, projection, defaults, composition, reward, or forecasts.

**Required reads:**

- `inventory-lab/src/config/demand.py`
- `inventory-lab/src/config/cost.py`
- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/sim/demand.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/tests/unit/test_demand.py`
- `inventory-lab/tests/unit/test_costs.py`
- `inventory-lab/tests/unit/test_scenario_config.py`

**Expected write surfaces:**

- `inventory-lab/src/config/_numeric.py`
- `inventory-lab/src/config/demand.py`
- `inventory-lab/src/config/cost.py`
- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/tests/unit/test_demand.py`
- `inventory-lab/tests/unit/test_costs.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `docs/config_schema.md`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Move the existing lead-time float32 rule into the helper.
2. Apply it to every demand and objective scalar with exact sign rules.
3. Reuse it for supplier/lead-time and remove only fully duplicated checks.
4. Add direct-model and bundle regressions and compare valid tensors.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_demand.py tests/unit/test_costs.py tests/unit/test_lead_time.py tests/unit/test_scenario_config.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/_numeric.py src/config/demand.py src/config/cost.py src/config/lead_time.py src/config/simulator.py src/sim/costs.py tests/unit/test_demand.py tests/unit/test_costs.py tests/unit/test_scenario_config.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Every affected model rejects all invalid numeric classes before allocation.
- [ ] Positive fields reject positive values narrowed to zero.
- [ ] Resolved sigma remains zero where demand mean is zero.
- [ ] Valid baseline and TS1 tensors remain unchanged.
- [ ] Only graph-derived combined checks remain in `CostModule`.

**Review focus:**

- One numeric source, sign preservation, failure timing, and graph-derived checks.

## Phase 2 - Author stochastic lead-time support

**Goal:** Every stochastic lead-time process has explicit support and baseline
uses the deliberate `[1, 11]` model.

**Status:** pending

**Depends on:** Phase 1 - Centralize executable numeric validation

**Scope:**

- Require non-null `clamp_max` for stochastic mode before allocation.
- Keep fixed-mode null support with projected-maximum-mean depth.
- Set baseline maximum 11; preserve TS1 bytes and maximum 95.
- Make stochastic fixtures explicit, update baseline digest only, and document
  projection/clipping plus the pipeline-depth consequence.

**Out of scope:**

- Lower bound, projection, moments, scope, forecasts, TS1, or historical runs.

**Required reads:**

- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/scenarios/baseline/lead_time.yaml`
- `inventory-lab/src/scenarios/ts1/lead_time.yaml`
- `inventory-lab/tests/fixtures/configs/lead_times/`
- `inventory-lab/tests/unit/test_lead_time.py`
- `agent/src/reference_run_specs/baseline_mlp_train.json`

**Expected write surfaces:**

- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/scenarios/baseline/lead_time.yaml`
- `inventory-lab/tests/fixtures/configs/lead_times/*.yaml`
- `inventory-lab/tests/unit/test_lead_time.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `agent/src/reference_run_specs/baseline_mlp_train.json`
- `agent/tests/test_reference_run_specs.py`
- `docs/config_schema.md`
- `docs/math_appendix.md`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Require explicit stochastic maximum and restrict derivation to fixed mode.
2. Set baseline 11 and make fixture maxima explicit.
3. Test exact boundaries plus CPU seed 42, batch 4096, requiring an E-2 sample
   above 5 and none outside `[1, 11]`.
4. Update only the baseline RunSpec digest and documentation.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_lead_time.py tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_selected_scenario_parity.py -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m pytest agent -q -k reference_run_specs -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/lead_time.py src/sim/lead_time.py tests/unit/test_lead_time.py tests/unit/test_scenario_config.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Stochastic null maximum fails; fixed null maximum still derives depth.
- [ ] Baseline is exactly `[1,11]` and the seeded regression passes.
- [ ] TS1 is byte-identical with maximum 95.
- [ ] Only the baseline RunSpec digest changes and matches its scenario.
- [ ] Documentation calls 11 authored support and makes no performance claim.

**Review focus:**

- Scientific meaning, exact support, fixed test parameters, and digest migration.

## Phase 3 - Make lost-sales selectors unit explicit

**Goal:** Evaluation distinguishes lost units from penalty cost.

**Status:** pending

**Depends on:** none

**Scope:**

- Replace `lost_sales` with `lost_sales_units` and `lost_sales_cost`,
  mapped to `total_lost_units` and `lost_sales_cost`.
- Update maintained protocols and both RunSpecs to units; delete the obsolete
  composite fixture and document units.

**Out of scope:**

- Fulfillment, penalties, stockout/service semantics, or historical outputs.

**Required reads:**

- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/fixtures/evaluation_quick.yaml`
- `agent/src/reference_run_specs/baseline_mlp_train.json`
- `agent/src/reference_run_specs/ts1_dynamic_ss_evaluate.json`

**Expected write surfaces:**

- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `inventory-lab/tests/fixtures/evaluation_quick.yaml` deletion
- `agent/src/reference_run_specs/baseline_mlp_train.json`
- `agent/src/reference_run_specs/ts1_dynamic_ss_evaluate.json`
- `agent/tests/test_reference_run_specs.py`
- `docs/config_schema.md`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Replace literals and mapping.
2. Add two episodes with means 4 lost units and 60 penalty cost.
3. Update RunSpecs, remove the fixture, and document units.
4. Add an exact-token source/config search gate.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/regression/test_evaluation.py tests/regression/test_tracking.py tests/unit/test_config.py -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m pytest agent -q -k "reference_run_specs or run_spec" -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/evaluation.py src/evaluation/monte_carlo.py src/evaluation/reporting.py tests/regression/test_evaluation.py tests/regression/test_tracking.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Unequal-unit probe reports 4 units and 60 cost.
- [ ] Exact selector `lost_sales` is rejected.
- [ ] Both RunSpecs use units without other intent changes.
- [ ] No alias, dual write, or obsolete fixture remains.

**Review focus:**

- Unit integrity, clean cutover, and unchanged simulator accounting.

## Phase 4 - Materialize and hash execution truth

**Goal:** `ScenarioComponents` contains explicit resolved tensors, including
initial inventory, and produces a complete device-independent digest.

**Status:** pending

**Depends on:** Phase 0 - Enforce the minimal compiled-graph contract; Phase 1 - Centralize executable numeric validation; Phase 2 - Author stochastic lead-time support

**Scope:**

- Replace `initial_inventory_fn` with float32
  `initial_inventory_template` owned by `ScenarioComponents`.
- Make `SimState.zeros()` consume the template and remove callable
  initialization from rollout/environment construction.
- Add `scenario_components_digest()`, SHA-256 schema 1.
- Frame each field as unsigned 8-byte big-endian name length, UTF-8 name,
  unsigned 8-byte payload length, and payload.
- Encode scalars/maps as canonical JSON: sorted keys, compact separators,
  no NaN, and maps as sorted `[key,value]` lists to preserve integer keys.
- Encode tensors as canonical dtype name, rank, signed 8-byte big-endian
  dimensions, byte length, and contiguous CPU C-order bytes.
- Hash in exact order:
  1. schema version and source scenario digest;
  2. graph IDs, counts, mappings, names, and scalar flags;
  3. every runtime graph tensor, including masks, adjacency, action maps,
     costs, bounds, capacity tensors, supplier capacity,
     `edge_sku_mask_f32`, and `retailer_indices`;
  4. actual cost tensors;
  5. demand family/projections, mu, and sigma;
  6. lead-time mode/family/scope/projection/support and resolved edge and
     edge/SKU moments/reference tensors;
  7. initial-inventory template.
- Exclude device, object identity, policy, treatment, runtime, protocol,
  tracking, and routing.

**Out of scope:**

- Per-step hashing, cloning, policy/treatment identity, or receipts.

**Required reads:**

- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/graph/types.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/sim/demand.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/envs/factory.py`

**Expected write surfaces:**

- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_sim_state.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `docs/config_schema.md`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Materialize and test initial inventory/reset.
2. Expose actual costs and implement canonical framing.
3. Hash the exact ordered field list.
4. Add repeat, category-mutation, initial-state, and CPU tests.
5. Prove rollout reset and replay parity.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_scenario_config.py tests/unit/test_sim_state.py tests/unit/test_env_factory.py tests/unit/test_rollout_randomness.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/scenario.py src/config/__init__.py src/sim/state.py src/sim/costs.py src/sim/rollout.py src/envs/factory.py src/envs/vec_env.py tests/unit/test_scenario_config.py tests/unit/test_sim_state.py tests/unit/test_env_factory.py tests/unit/test_rollout_randomness.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Components expose a template and no initialization callable.
- [ ] Initial/reset inventories match pre-phase CPU behavior bitwise.
- [ ] Mutating every semantic category changes execution but not source digest.
- [ ] Repeated loads produce identical lowercase SHA-256.
- [ ] Frame contains no device or object identity.

**Review focus:**

- Complete field coverage, canonical framing, initial-state identity, and replay.

## Phase 5 - Persist and verify execution identity

**Goal:** Successful evaluation verifies components before/after rollout and
persists one identity across all outputs.

**Status:** pending

**Depends on:** Phase 4 - Materialize and hash execution truth

**Scope:**

- Hash immediately before rollout work and after all groups, outside
  `inventory_lab.rollout.synchronized_cycle`; fail success on mismatch.
- Add source/execution digest, schema, and algorithm to result metadata,
  `summary.json`, standalone `manifest.json`, and
  `execution_identity.json`.
- Validate consistency before the first output write.
- Make `build_scenario_manifest()` accept components and completed identity.
- Preserve receipt schema 1; artifact hashes bind the new file.

**Out of scope:**

- Receipt fields, per-step hashing, treatment identity, or historical runs.

**Required reads:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/examples/ss/evaluate.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/src/experiments/run_receipt.py`

**Expected write surfaces:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/examples/ss/evaluate.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `inventory-lab/tests/unit/test_manifest.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `agent/tests/test_experiment_treatment_worker.py`
- `docs/config_schema.md`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Add pre/post verification and immutable result metadata.
2. Define strict identity JSON and pre-write validation.
3. Update standalone manifests/examples.
4. Add pre-run and policy-triggered mutation probes.
5. Verify managed artifact enumeration with receipt schema unchanged.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_manifest.py tests/regression/test_evaluation.py tests/regression/test_tracking.py -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m pytest agent -q -k "experiment_treatment_worker or run_receipt" -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/evaluation/monte_carlo.py src/evaluation/manifest.py src/evaluation/reporting.py examples/ss/evaluate.py examples/mlp/evaluate.py tests/unit/test_manifest.py tests/regression/test_evaluation.py tests/regression/test_tracking.py
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory agent python -m mypy --config-file pyproject.toml
git diff --check
```

**Acceptance checks:**

- [ ] During-run mutation fails before success or output.
- [ ] Identity JSON reloads and exactly matches result, summary, and manifest.
- [ ] Managed receipts bind it and remain schema 1.
- [ ] No digest work occurs inside the synchronized cycle.

**Review focus:**

- Mutation timing, pre-write consistency, rank-zero persistence, and artifact agreement.

## Phase 6 - Consolidate policy construction config

**Goal:** All maintained neural observation/action paths use one self-contained
validated policy contract with explicit time scaling.

**Status:** pending

**Depends on:** none

**Scope:**

- Add required positive `time_scale_steps` to frozen
  `ObservationConstructionConfig`; use it only for the time feature.
- Use that model throughout maintained neural builders, factories, envs,
  adapters, examples, and policy contexts.
- Freeze `ActionConfig`; pass it directly to `decode_actions()` and envs;
  delete loose scalars and `NonNegativityMethod`.
- Assert raw-action finiteness using the exact primitive above.
- Update maintained policy YAML and baseline fresh-MLP RunSpec with
  `time_scale_steps` equal to current training horizon.
- Cut bundles to schema 4, persist exact model dumps plus learned transform
  state, reject schema 3, and remove `ObservationConfig` and policy
  `episode_length` exports.

**Out of scope:**

- Feature order/dimension, normalization algorithm, finite action mathematics,
  feasibility, architecture, or schema-3 loading.
- General local-policy construction and evaluation, whose implementations may
  consume public state, graph, and decision-time inputs directly and must
  return canonical simulator actions.

**Required reads:**

- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/config/training.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/envs/actions.py`
- `inventory-lab/src/envs/__init__.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/training/policy_adapters.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/examples/mlp/policy/policy.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `inventory-lab/examples/configs/policies/`
- `agent/src/reference_run_specs/baseline_mlp_train.json`

**Expected write surfaces:**

- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/config/training.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/envs/actions.py`
- `inventory-lab/src/envs/__init__.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/training/policy_adapters.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/examples/mlp/policy/policy.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `inventory-lab/examples/configs/policies/*.yaml`
- `inventory-lab/tests/unit/test_actions.py`
- `inventory-lab/tests/unit/test_observations.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `agent/src/reference_run_specs/baseline_mlp_train.json`
- `agent/tests/test_reference_run_specs.py`
- `docs/config_schema.md`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Define authoritative frozen models and time-scale behavior.
2. Replace duplicate runtime types, loose action parameters, and exports.
3. Add async finite assertion and CPU/CUDA profiler guards.
4. Migrate adapters, examples, YAML, and RunSpec.
5. Implement schema-4 serialization/reload with no schema-3 path.
6. Prove bundled time scale is independent of evaluation horizon.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_actions.py tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_env_factory.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m pytest agent -q -k "reference_run_specs or run_spec" -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/policy.py src/config/training.py src/config/__init__.py src/envs src/training/policy_adapters.py examples/mlp tests/unit/test_actions.py tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_env_factory.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Invalid scales fail before allocation and `time_scale_steps` is required.
- [ ] Scale 90 evaluated at horizon 365 still emits `time_step / 90`.
- [ ] Non-finite actions fail closed without action-path host sync.
- [ ] Finite feature order/dimension and action results are unchanged.
- [ ] Schema 4 reloads exact configs/transform; schema 3 fails.
- [ ] No runtime `ObservationConfig`, `NonNegativityMethod`, or policy
      `episode_length` remains.

**Review focus:**

- Self-containment, time-scale ownership, clean exports, and CUDA-safe assertions.

## Phase 7 - Make trajectory artifacts truthful

**Goal:** Schema 2 distinguishes requested actions from realized receipts with
exact reloadable metadata.

**Status:** pending

**Depends on:** none

**Scope:**

- Keep `actions` as `(B,T,F)` requests; rename the destination aggregation
  to `realized_inbound_shipments_by_node_sku` as `(B,T,N,K)`.
- Persist `trajectories/schema.json` with version, names, storage dtype,
  concrete shape, dimensions, units, and transition stage for every tensor.
- Add a constrained request/realization case.

**Out of scope:**

- Requested node/SKU aggregation, transition changes, or historical rewrite.

**Required reads:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/regression/test_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `docs/config_schema.md`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Rename the field/buffers without changing construction.
2. Persist exact schema JSON beside tensors.
3. Add difference and reload regressions.
4. Remove every current-source old-name reference.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py tests/regression/test_evaluation.py tests/regression/test_tracking.py -m "not gpu and not slow" -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/sim/rollout.py src/evaluation/reporting.py tests/performance/test_rollout.py tests/regression/test_evaluation.py tests/regression/test_tracking.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Constrained probe records exact request and smaller realized receipt.
- [ ] Saved trajectories contain schema 2 and no old field/file.
- [ ] Reload validates dtype, shape, dimensions, units, and stage.
- [ ] Trajectory-disabled allocation/behavior is unchanged.

**Review focus:**

- Naming, aggregation stage, schema completeness, and trajectory-off behavior.

## Phase 8 - Remove full-state KPI subsetting

**Goal:** Partial final-cycle KPI extraction selects accumulator prefixes and
constructs no temporary `SimState`.

**Status:** pending

**Depends on:** none

**Scope:**

- Add `row_count: int | None` to `compute_episode_kpis()`; select contiguous
  prefix `0:row_count` at each accumulator read.
- Validate `1 <= row_count <= batch_size` without reading a device tensor.
- Compute VaR/CVaR only over selected rows.
- Replace rollout state construction and delete `SimState.subset()` plus
  `_subset_policy_inputs()`.
- Preserve values, ordering, warmup, and replay.

**Out of scope:**

- Formula, batching, termination, randomness, or performance claims.

**Required reads:**

- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/tests/unit/test_sim_state.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/tests/unit/test_sim_state.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Add full/partial parity including selected VaR/CVaR.
2. Implement prefix selection at accumulator reads.
3. Remove subset code and update rollout.
4. Assert profiling does not index physical state, forecasts, or pipeline.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_sim_state.py tests/unit/test_kpi.py tests/unit/test_rollout_randomness.py tests/performance/test_rollout.py -m "not gpu and not slow" -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/sim/state.py src/sim/kpi.py src/sim/rollout.py tests/unit/test_sim_state.py tests/unit/test_kpi.py tests/unit/test_rollout_randomness.py tests/performance/test_rollout.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Full/partial deterministic outputs are bitwise equal, including VaR/CVaR.
- [ ] No state/policy-input subset API or production call remains.
- [ ] Partial extraction reads only KPI accumulators.
- [ ] Replay and partial-cycle tests retain meaning and pass.

**Review focus:**

- Population, prefix validation, tail risk, and absence of physical-state copies.

## Phase 9 - Remove speculative network configuration

**Goal:** Public topology truth is only scenario bundles and compiled graphs.

**Status:** pending

**Depends on:** Phase 0 - Enforce the minimal compiled-graph contract

**Scope:**

- Delete `config/network.py` and public exports.
- Remove current tests/docs promising future YAML topology.
- Add obsolete-symbol, public load/compile, package, example, and assistant
  dependency gates; reconcile final documentation.

**Out of scope:**

- Replacement authoring API, catalog changes, or composite config.

**Required reads:**

- `inventory-lab/src/config/network.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/pyproject.toml`
- `inventory-lab/README.md`
- `agent/tests/test_inventory_lab_dependency.py`

**Expected write surfaces:**

- `inventory-lab/src/config/network.py` deletion
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/README.md`
- `docs/config_schema.md`
- `docs/math_appendix.md`
- `inventory-lab/tests/unit/test_config.py`
- `inventory-lab/tests/unit/test_scenario_catalog.py`
- `agent/tests/test_inventory_lab_dependency.py`
- `plans/simulator-config-simplification.md` phase bookkeeping

**Implementation order:**

1. Confirm public scenario/graph coverage.
2. Delete models/exports without aliases.
3. Remove obsolete promises and add exact symbol search.
4. Run package-resource, example, and assistant dependency checks.
5. Close architecture documentation.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_scenario_catalog.py tests/unit/test_graph_compiler.py -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m pytest agent -q -k "inventory_lab_dependency or reference_run_specs" -p no:cacheprovider
uv run --directory inventory-lab python -c "from inventory_lab.config import load_scenario; print(load_scenario('baseline').reference.id)"
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Old module and public imports fail.
- [ ] No supported source/docs promise the removed types or YAML workflow.
- [ ] Baseline and TS1 load only through bundles and exact CSV contract.
- [ ] Public import, package-resource, example, and assistant checks pass.
- [ ] Final docs state one topology/config source of truth.

**Review focus:**

- Complete removal, imports, package resources, and documentation consistency.

## Final Validation Commands

Run from the repository root after all phases and before fresh integration review:

```bash
uv lock --check
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -v -p no:cacheprovider
uv run --package inventory-lab-assistant python -m ruff check agent
uv run --directory agent python -m mypy --config-file pyproject.toml
uv run --package inventory-lab-assistant python -m pytest agent -v -p no:cacheprovider
git diff --check
```

## Deferred GPU Validation

This is outside CPU completion and becomes eligible only after every phase,
final CPU validation, and fresh repository-wide review pass, with no later
product-source changes. Run through `$validate-single-gpu-runtime` on exactly
one visible CUDA GPU.

```bash
nvidia-smi
uv run --directory inventory-lab python -m pytest tests/unit/test_actions.py tests/unit/test_vec_env.py tests/performance/test_rollout.py -m "gpu and not slow" -q -p no:cacheprovider
uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -m "gpu and performance" -q -p no:cacheprovider
```

Record GPU model, driver/runtime, reviewed source commit, commands, exit codes,
profiler results, throughput, peak memory, asynchronous finite-action failure,
CPU/CUDA digest equality, and absence of digest/host-sync work inside the named
rollout range. CPU passes, skips, or unavailable CUDA are not GPU evidence and
do not block CPU completion.
