# Retail network scenario: 18 nodes and 100 SKUs

## Execution State

**Current Phase:** Phase 2 - Package the scenario and demonstrate evaluation
**Status:** complete
**Next Phase:** none
**Final Review:** in_progress
**Approval Gate:** Explicit invocation of $implement-plan with this plan path
**Integration Target:** min-sim-changes

## Goal

Based on `min-sim-changes` at `e3107d4`.

Publish `retail_18n_100sku_v1`, a version-controlled scenario that users can
select with the existing `--scenario` argument when comparing policies.
Use daily steps, nonperishable general merchandise, stochastic integer demand,
and stochastic integer shipment delays. For this scenario, policy forecasts
must equal the actual distributions' expected values, including their actual
standard deviations. These are known distribution moments, not future draws.

The parameters below are synthetic benchmark assumptions, not a calibration
to a particular retailer. Implement only the support needed for this scenario.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/config_schema.md`
- `docs/math_appendix.md`
- `plans/new-config-plan.md`

## Global Constraints

- Keep the existing scenario manifest, six graph CSVs, catalog, loader, and
  separate caller-owned policy/runtime/evaluation inputs.
- Add two distribution families in the existing simulator modules: negative
  binomial demand and categorical lead time (explicit days and probabilities).
- Preserve existing Normal/deterministic behavior, default forecasts, and
  seeded trajectories for `baseline` and `ts1`. Their Normal forecasts remain
  pre-projection parameters; the new families expose their actual moments.
- Use stationary, independent store/SKU demand. Lead times are independent
  across lanes/days, shared by all SKUs dispatched on a lane on the same day.
- Alternate routes are available actions. The existing dynamic `(s, S)` policy
  remains a primary-route benchmark, including its existing safety-stock
  approximation. Do not implement fallback routing or alter its formulas.
- Exclude seasonality, promotions, correlated disruptions, perishable stock,
  finite supplier inventory, new policy algorithms, training changes, general
  distribution registries, topology DSLs, and new dependencies.

## Scenario specification

### Topology

| Tier | Count | Assignment |
| --- | ---: | --- |
| Suppliers | 4 | Pair A supplies SKUs 1–50; pair B supplies 51–100. Each supplier connects to both DCs. First supplier in each pair is primary; second is alternate. |
| Regional DCs | 2 | Full assortment; one per region. Each supplies every warehouse. |
| Local warehouses | 4 | Full assortment; two per region. Local DC is primary, other DC alternate. |
| Stores | 8 | Full assortment; two primarily served by each warehouse. Other warehouse in the same region is alternate. |

Expected totals: 18 nodes, 14 replenishment locations, 32 directed lanes,
100 SKUs, 800 store/SKU demand entries, and 2,800 eligible lane/SKU actions.
Every nonsupplier node/SKU has two eligible inbound sources.

Use existing `SUPPLIER`, `DC`, `WAREHOUSE`, and `RETAILER` node types, with
stable numeric IDs and a documented mapping to regions and compiler-generated
names. Use `INBOUND` for supplier lanes and `DELIVERY` for downstream lanes;
use edge overrides for distribution differences. Give primary edges rank 1
and alternates rank 2. SKU row presence defines supplier eligibility.

### Demand

Use negative binomial demand with mean `mu` and variance
`mu + mu**2 / r`. Retain the current per-node/per-SKU `mean` and `std`
configuration shape to avoid adding a second parameterization to the API.
For this family require `std**2 > mean > 0`, and derive
`r = mean**2 / (std**2 - mean)` from the resolved parameters.

| Class | SKU count | Base mean, units/store/day | r used to author std |
| --- | ---: | ---: | ---: |
| Fast | 20 | 8–20 | 12 |
| Medium | 50 | 2–7 | 4 |
| Slow | 30 | 0.1–1 | 0.5 |

Each 50-SKU supplier group contains 10 fast, 25 medium, and 15 slow SKUs.
Within each group/class, assign evenly spaced base means across the stated
range. Apply store factors `0.75, 0.90, 1.10, 1.25` in each region, then compute
each store/SKU standard deviation from its adjusted mean and class `r`.
Commit all 800 explicit parameter pairs. Demand occurs only at stores.

Retain the existing demand projection declarations (`clamp_zero`, `round`)
for the new family; samples are already nonnegative integers, so no Normal
projection is performed. Reject other projection settings for this family.

### Lead times

Use `family: categorical`, `mode: stochastic`, `sampling_scope: edge_day`,
and the existing discrete arrival-bucket semantics. Add a `probabilities`
mapping of integer day to probability to group/override parameters. Categorical
groups supply this mapping instead of mean/std; an edge override replaces the
whole mapping. Do not add named distribution profiles or partial PMF merges.

| Lane role | Days: probability | Expected days |
| --- | --- | ---: |
| Primary supplier → DC | 5: .10, 7: .60, 10: .25, 14: .05 | 7.90 |
| Alternate supplier → DC | 3: .20, 5: .65, 8: .15 | 5.05 |
| Local DC → warehouse | 1: .15, 2: .70, 4: .15 | 2.15 |
| Other DC → warehouse | 2: .20, 3: .65, 5: .15 | 3.10 |
| Primary warehouse → store | 1: .85, 2: .12, 4: .03 | 1.21 |
| Alternate warehouse → store | 1: .55, 2: .35, 4: .10 | 1.65 |

Author `clamp_min: 1`, `clamp_max: 14`, and `integer_projection: round`.
Categorical support must lie inside the declared bounds; sample the authored
integers directly, with no clipping or rounding. Require `edge_day` for this
new family. Validate finite nonnegative probabilities, positive integer days,
nonempty support, and a sum of one within absolute tolerance `1e-6`.
Normalize only accepted floating-point sum error, then compute forecast mean
and standard deviation from the exact resolved sampling probabilities.

These are dispatch-to-arrival delays. Source shortages and capacity limits
remain separate feasibility effects. The alternate supplier represents a
faster, more expensive replenishment option.

### Inventory, suppliers, and costs

- Use the current uncapacitated, infinite-stock supplier model initially.
  Include the two capacity CSVs with headers only. Use zero minimum shipment
  quantities and unbounded maxima so arbitrary capacity choices do not dominate
  the first benchmark.
- Set initial inventory to the ceiling of 14 days of primary downstream mean
  demand at each DC, 7 days at each warehouse, and 4 days at each store.
  Commit these quantities; initialization must not depend on the selected policy.
- Author positive holding costs at all 14 decision locations, positive fixed
  ordering costs, and positive store lost-sales penalties so the existing
  dynamic `(s, S)` policy can run. Document the chosen synthetic currency/unit
  assumptions and actual per-line/per-shipment charging semantics.
- Set faster supplier and alternate downstream lanes to higher shipping costs
  than their primary counterparts. Check graph costs plus objective surcharges
  together so transportation costs are not accidentally counted twice.

## Phase 1 - Add the two processes and their moments

**Goal:** The existing simulator samples the new distributions and exposes their actual moments.

**Status:** complete

**Depends on:** none

**Scope:**

- Add only negative binomial demand and categorical edge-day lead times,
  their resolved moments, execution identity, and integration coverage.

**Out of scope:**

- Packaged scenario authoring, policy changes, and all global exclusions.

**Required reads:**

- `inventory-lab/src/config/demand.py`
- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/sim/demand.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/forecast.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/buffers.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/tests/unit/test_demand.py`
- `inventory-lab/tests/unit/test_lead_time.py`
- `inventory-lab/tests/unit/test_scenario_config.py`

**Expected write surfaces:**

- `inventory-lab/src/config/{demand,lead_time,scenario}.py`
- `inventory-lab/src/sim/{demand,lead_time,forecast,policy_inputs,transition,rollout,buffers}.py`
- `inventory-lab/tests/unit/test_{demand,lead_time,policy_inputs,scenario_config,rollout_randomness,transition,new_distribution_families}.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`
- `docs/config_schema.md`
- `docs/math_appendix.md`
- `plans/new-config-plan.md` coordinator bookkeeping

**Implementation order:**

1. Extend the existing strict models with the family-specific validation above.
   Preserve old config shapes. Validate derived execution parameters in float32
   at setup, including finite positive negative-binomial shape/scale and finite
   moments; reject invalid combinations instead of silently changing families.
2. Sample negative binomial demand using a tensorized Gamma–Poisson mixture
   with the existing explicit demand generator. Keep the existing sample
   signature, float32 integer outputs, device placement, and scratch-buffer
   contract. Resolve a generator-aware Gamma primitive supported by the pinned
   Torch runtime; contain any unavoidable private primitive in this module.
3. Resolve per-edge categorical probability tensors once at construction and
   sample with the existing actual-lead-time generator. Support both existing
   lead-time entry points, including `(actual, clipped)` from `sample_edge_day`
   with all-false clipping flags and `(B, E, K)` from `sample`.
4. Populate existing `mu`/`sigma` and `mu_e`/`sigma_e` accessors with actual
   moments for the new families so configured policy inputs work without a
   provider or forecast file. Update Normal-only descriptions where necessary.
   Keep forecasts floating point and keep validation out of the per-step path.
5. Extend resolved execution hashing to cover every new executable sampling
   tensor, including dispersion and categorical support/probabilities. Add
   family-specific fields without altering old-family digest encoding. Preserve
   existing before/after construction and evaluation identity checks.
6. Exercise existing buffered/unbuffered rollout and environment paths. Make
   only necessary family-dispatch adjustments; retain transitions, action
   semantics, random-stream separation, and fixed-topology reproducibility.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_demand.py tests/unit/test_lead_time.py tests/unit/test_policy_inputs.py tests/unit/test_scenario_config.py tests/unit/test_rollout_randomness.py tests/unit/test_transition.py tests/unit/test_new_distribution_families.py tests/regression/test_forecast_monte_carlo_pairing.py -m "not gpu" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_new_distribution_families.py -m gpu -q
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [x] New-family validation rejects invalid moments, PMFs, support, and mixtures
  of family-specific fields; old configurations still load.
- [x] Seeded samples have the correct integer support, shapes, device, and
  repeatability; independent statistical checks match means/variances with
  sampling-error-based tolerances, including slow demand and one-day delays.
- [x] Forecasts match analytic moments; changing a forecast provider does not
  change actual-process draws under the same execution topology.
- [x] Lead-time draws are shared across SKUs on a lane; deterministic PMF cases
  arrive at the correct step through the real pipeline.
- [x] Execution identity detects changed new-family sampling parameters, even
  when two lead-time PMFs share their first two moments.
- [x] Existing Normal/deterministic sampling, forecasts, and baseline/TS1
  regression checks remain unchanged. No per-step host transfers are added.

**Review focus:**

- Sampling versus forecast moments, old-family compatibility, named-generator
  isolation, PMF mutation identity, scratch-buffer reuse, and CUDA residency.

## Phase 2 - Package the scenario and demonstrate evaluation

**Goal:** Installed users can select and evaluate the complete shared scenario.

**Status:** complete

**Depends on:** Phase 1 - Add the two processes and their moments

**Scope:**

- Author the specified scenario, package it, and document and test evaluation.

**Out of scope:**

- Additional process families, RL training, new policies, and all global exclusions.

**Required reads:**

- `inventory-lab/src/scenarios/baseline/`
- `inventory-lab/src/scenarios/ts1/`
- `inventory-lab/src/scenarios/catalog.yaml`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/tests/unit/test_scenario_catalog.py`
- `inventory-lab/tests/regression/test_packaged_scenarios.py`
- `inventory-lab/pyproject.toml`
- `inventory-lab/examples/ss/evaluate.py`

**Expected write surfaces:**

- `inventory-lab/src/scenarios/retail_18n_100sku_v1/`
- `inventory-lab/src/scenarios/catalog.yaml`
- `inventory-lab/pyproject.toml`
- `inventory-lab/tests/unit/test_scenario_catalog.py`
- `inventory-lab/tests/unit/test_selected_scenario_parity.py`
- `inventory-lab/tests/scenario_cases.py`
- `inventory-lab/tests/regression/test_{packaged_scenarios,retail_network_scenario}.py`
- `inventory-lab/examples/configs/evaluation/retail_18n_100sku.yaml`
- `inventory-lab/README.md`
- `inventory-lab/examples/README.md`
- `inventory-lab/tests/README.md`
- `docs/config_schema.md`
- `plans/new-config-plan.md` coordinator bookkeeping

**Implementation order:**

1. Create `inventory-lab/src/scenarios/retail_18n_100sku_v1/` with
   `scenario.yaml`, `demand.yaml`, `lead_time.yaml`, `objective.yaml`,
   `initial_state.yaml`, `supplier.yaml`, the six graph CSVs, and `README.md`.
   Register it in `inventory-lab/src/scenarios/catalog.yaml`.
2. Generate repetitive authoring rows with a small one-off script if useful;
   commit the expanded data. Do not add a generator framework, runtime
   generation, or a second authoritative network specification.
3. Add a scenario-specific regression test for counts, assortment, regional
   routes, 800 positive demand entries, primary/alternate eligibility, and
   distribution moments. Check every SKU has a complete supplier-to-store path.
4. Update catalog and wheel tests that currently hard-code two scenarios. Load
   all three from an installed wheel outside the repository. Include the new
   README as package data so assumptions accompany installed configurations.
5. Run a bounded CPU evaluation through the existing dynamic `(s, S)` CLI.
   Also use a focused test policy that requests an alternate route to prove
   that eligibility and shipment flow work; do not ship a new routing policy.
6. Document selection by scenario ID, the topology/parameter assumptions,
   primary-only benchmark behavior, and forecast semantics in the bundle README
   and existing config/example docs. Include a separate caller-owned evaluation
   example with fixed seeds, 60 warm-up days and 365 measurement days; this is
   a suggested experiment protocol, not a required long validation run.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_scenario_catalog.py tests/unit/test_selected_scenario_parity.py tests/regression/test_packaged_scenarios.py tests/regression/test_retail_network_scenario.py -m "not gpu" -q
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab python examples/ss/evaluate.py --scenario retail_18n_100sku_v1 --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir "$PLAN_RUN_DIR/retail-smoke"
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [x] Installed users can load `retail_18n_100sku_v1` without generation or
  repository-relative data dependencies.
- [x] Graph counts are exactly 18 nodes, 32 lanes, 100 SKUs and 2,800 actions;
  primary routes cover all 1,400 decision-node/SKU pairs.
- [x] Default forecasts equal the new actual distributions' moments to
  float32 tolerance and remain constant through stationary rollouts.
- [x] CPU evaluation produces finite costs and valid inventory/KPIs and saves
  scenario/execution identities; equal seeds and batching reproduce results.
- [x] Primary and alternate route tests pass; benchmark quality or optimality
  is not an acceptance condition.
- [x] The diff contains only necessary library/configuration tests, packaged
  data, and documentation. No assistant or development-workspace changes.

**Review focus:**

- Assortment/routing completeness, distribution and initial-inventory arithmetic,
  actual cost charging, installed resources, and reproducible public evaluation.

## Evaluation guidance

### Interpreting later RL comparisons

The intended learning opportunities are source selection, paying for faster
replenishment when needed, and coordinating inventory across tiers. A gain over
the built-in primary-only `(s, S)` policy is plausible, not a promised outcome.
The 100 SKUs mostly form separate inventory problems without shared capacity;
increasing SKU count increases the learning/action burden more than it creates
cross-SKU coordination. Do not add constraints merely to manufacture an RL win.

For later policy experiments, compare against the existing policy first, then
a tuned `(s, S)` baseline with a simple alternate-route rule before attributing
gains to RL. Baseline tuning and routing-policy implementation are outside this
configuration plan. Use identical forecasts, costs, initial inventory, held-out
episode seeds, and fixed execution topology across policies. Report total cost,
fill rate, and paired cost differences with uncertainty across episodes, and
repeat RL training with multiple seeds. Check whether one route dominates
before interpreting a learned routing strategy. No training campaign or target
improvement percentage is required to publish this scenario.

## Runtime and validation setup

Commands run from the assigned worktree, with `PLAN_RUN_DIR` set to the private
run directory. Set `UV_PROJECT_ENVIRONMENT=$PLAN_RUN_DIR/venv`, `UV_NO_SYNC=1`,
`UV_CACHE_DIR=$PLAN_RUN_DIR/uv-cache`, `PYTHONDONTWRITEBYTECODE=1`, and direct
Hypothesis, mypy, Ruff, and temporary files into the same runtime directory.
Use a private environment with editable library/assistant imports verified to
resolve inside this worktree. Read-only sharing of installed third-party
packages is permitted; do not sync or mutate the launching environment.

The coordinator captures exact commands, results, and source fingerprints in
runtime evidence and the run ledger. Baseline failures block execution. The
available GB300 is used for bounded new-family GPU tests under the UUID lock;
those checks require real execution, not all-skipped success. Sandbox GPU
failures must be retried outside the sandbox. No multi-GPU or broad performance
campaign is included. No deferred GPU gate is declared.

## Baseline Validation Commands

```bash
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_demand.py tests/unit/test_lead_time.py tests/unit/test_policy_inputs.py tests/unit/test_scenario_config.py tests/unit/test_rollout_randomness.py tests/unit/test_transition.py tests/regression/test_forecast_monte_carlo_pairing.py -m "not gpu" -q
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

## Final Validation Commands

```bash
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not multi_gpu and not performance and not live" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_new_distribution_families.py -m gpu -q
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab python examples/ss/evaluate.py --scenario retail_18n_100sku_v1 --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir "$PLAN_RUN_DIR/retail-final-smoke"
git diff --check
```

The full CPU selection covers the simulator, RL/Gym adapters, configuration,
and installed-wheel regression. Per user direction, assistant-worker integration
is excluded because the assistant runs from a separate branch. Report
executed/skipped counts.
Completion requires both phases and a clear independent final review, not an
RL improvement or a long experiment. No push, PR, merge, or rebase is authorized.
