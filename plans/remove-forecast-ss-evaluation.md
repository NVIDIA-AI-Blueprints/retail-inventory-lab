# Remove Experiment-Specific Forecast-Bias Convenience Code

Remove the static lead-time percentage-bias provider, its specialized
configuration and semantic-echelon coupling, and the high-level
`run_forecast_ss_evaluation` entry point. Retain only the simulator capabilities
and generic APIs needed for an external agent to construct forecast-aware
experiments with arbitrary state-to-action policies and forecasters.

## Execution State

**Current Phase:** Phase 2 - Make action metrics explicit and auditable
**Status:** pending
**Next Phase:** Phase 3 - Verify installed orchestration and public documentation
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `plans/remove-forecast-ss-evaluation.md`
- `plans/removed-functionality.md`
- `inventory-lab/src/sim/forecast.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/policies/forecast_ss.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `pyproject.toml`
- `README.md`
- `inventory-lab/README.md`

## Global Constraints

- This repository retains core simulation behavior and generic extension
  contracts only. Static percentage-bias treatment construction and high-level
  forecast experiment assembly belong to an external experiment agent.
- Do not add replacement agent code, skills, treatment runners, report
  generators, compatibility wrappers, deprecation aliases, module tombstones,
  or forwarding imports anywhere in this repository.
- `plans/removed-functionality.md` is the durable migration checklist for the
  external agent. It records removed behavior but is not a live API,
  implementation surface, or reason to retain product code.
- Delete `inventory-lab/src/config/lead_time_forecast.py`,
  `inventory-lab/src/sim/lead_time_forecast.py`, and
  `inventory-lab/src/evaluation/forecast.py`; remove their package exports and
  every live reference to their module paths and symbols.
- Remove `StaticMeanLeadTimeForecastConfig`, `StaticMeanLeadTimeForecaster`,
  `LeadTimeEchelon`, `ECHELON_KEYS`, `run_forecast_ss_evaluation`, the three
  `ECHELON_*` constants, and `LeadTimeModule.echelon_indices_e` from live source,
  tests, examples, and public documentation.
- Preserve `LeadTimeForecaster`, `SimState.lead_time_forecast`, forecast
  validation, forecast trajectory capture, and the rollout order that assigns
  the current forecast immediately before calling the policy.
- Preserve the policy-agnostic structural contract of
  `run_monte_carlo_evaluation`: any callable mapping `SimState` to a
  simulator-compatible dense action `Tensor` remains supported without a base
  class, wrapper, or required attribute.
- Preserve `ForecastSSPolicy`, including its behavior of recomputing both `s`
  and `S` from the current `state.lead_time_forecast` on every invocation and
  independently for every batch row.
- Preserve generic lead-time capabilities: `edge_sku_day` and `edge_day`
  sampling, resolved `mu_e` and `sigma_e`, inclusive support properties,
  projection, clipping, device routing, and the public `(B, E, K)` sample
  contract. `edge_day` sampling must work for every otherwise-valid graph edge;
  it must not require one of three experiment-specific semantic echelons.
- Promote the existing environment-component assembly to the public generic
  `inventory_lab.envs.ExperimentComponents` and
  `inventory_lab.envs.load_experiment_components` API. This API owns config
  loading, device resolution, graph compilation, runtime capacity application,
  consistency validation, simulator-module construction, and initial-inventory
  construction for installed-package consumers. Do not duplicate that assembly
  in an agent, policy, evaluator wrapper, or second component factory.
- Add `action_metric_mask: Tensor | None = None` to
  `run_monte_carlo_evaluation` as a keyword-only parameter after the existing
  `lead_time_forecaster` parameter. Preserve every existing parameter's name,
  order, kind, and default; forward the new mask unchanged to `run_rollout`, and
  preserve the existing `None` behavior that includes every eligible action.
- Remove Monte Carlo's implicit `getattr(policy, "active_action_mask", None)`
  behavior. A caller may explicitly pass any compatible mask, including one
  obtained from `ForecastSSPolicy`, but a modular callable policy requires no
  attributes.
- Record `action_metric_scope`, `action_metric_count`, and
  `action_metric_indices` in `MonteCarloResult.metadata` for every evaluation.
  Scope is exactly `all_eligible` when the caller passes `None` and `explicit`
  when a mask is supplied; indices are sorted flat-action indices. The mask
  changes only request, acceptance, and constraint-binding metrics, never
  actions, feasibility, transitions, costs, rewards, or service KPIs.
- Validate an explicit action metric mask once at the Monte Carlo boundary,
  after graph and device resolution but before episode planning or distributed
  sharding. Require Boolean dtype, exact ``(graph.num_actions,)`` shape, and the
  resolved simulator device; permit an all-False mask. Derive the metadata from
  that validated selection so every rank reports the same scope, count, and
  indices even when a rank receives no local episodes. Retain `run_rollout`'s
  own validation for direct callers.
- Retain `ForecastSSPolicy.active_action_mask`, `active_action_count`, and
  `inactive_primary_count`. The active mask denotes positive-downstream-demand
  primary actions; alternative eligible routes and zero-demand primary actions
  remain valid simulator actions. Whether zero-demand primary actions are an
  experiment error is an external-agent validation policy, not a simulator
  topology restriction.
- Preserve `run_monte_carlo_evaluation` in-memory results,
  `run_policy_evaluation`, named demand and actual-lead-time streams, pairing
  provenance, randomness contract version 3, and distributed execution.
- Replace static-treatment-specific regression coverage with generic
  forecast-provider and common-random-number coverage using test-only
  forecasters. Do not reproduce bias fractions, semantic treatment labels, or
  the removed provider in a test helper.
- Do not change transition, cost, demand, actual lead-time, policy formula, KPI,
  warmup/measurement-window, or persistence semantics beyond removing the
  semantic-echelon restriction and making the action metric mask explicit.
- Remove stale public documentation without adding a removal, deprecation, or
  migration notice. Retained documentation may describe only the generic
  component resolver, forecaster injection, modular policy, explicit metric
  mask, and dynamic `ForecastSSPolicy` contracts.
- The installed package does not own experiment YAML, referenced component
  YAML, compute config, or compiled-network CSV inputs. Agent/orchestrator
  consumers provide those assets and may call `load_experiment(...,
  base_dir=...)` before `load_experiment_components` when automatic repository
  root discovery is unsuitable.
- Exact stale-reference searches exclude only `plans/`, where this executable
  plan, its run ledger, and `removed-functionality.md` remain as durable
  records.
- Prove the public orchestration boundary from a built wheel in an isolated
  temporary virtual environment, with no source-tree import and no dependency
  download.
- The supported VCS install target is the `inventory-lab/` subproject, using
  `#subdirectory=inventory-lab`. The root uv-workspace `pyproject.toml` is not a
  Python distribution. Public install instructions and the isolated smoke must
  exercise the subdirectory-qualified form.
- This repository plan proves that the installed library exposes every generic
  primitive required by an external agent; it does not implement that agent.
  Deployment of the removal remains gated by the external-owner conformance
  checklist in `plans/removed-functionality.md`.
- Use only the listed write surfaces. Do not edit dependency metadata,
  generated artifacts, experiment outputs, caches, or `workspace/` fixtures.
- All completion gates are CPU-only. No hot-path tensor algorithm or GPU device
  contract is intentionally changed.

## Baseline Validation Commands

Run from the repository root before Phase 0:

```bash
uv run --directory inventory-lab python -m ruff check src/config/lead_time_forecast.py src/sim/lead_time.py src/sim/lead_time_forecast.py src/evaluation tests/unit/test_lead_time.py tests/unit/test_lead_time_forecast.py tests/unit/test_forecast_evaluation_api.py tests/unit/test_forecast_ss_policy.py tests/regression/test_static_forecast_evaluation.py
uv run --directory inventory-lab python -m pytest tests/unit/test_lead_time.py tests/unit/test_lead_time_forecast.py tests/unit/test_forecast_evaluation_api.py tests/unit/test_forecast_ss_policy.py tests/regression/test_static_forecast_evaluation.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
```

## Phase 0 - Remove specialized forecast-bias components

**Goal:** The package no longer contains the static percentage-bias config,
provider, evaluator, semantic-echelon coupling, or their specialized tests, and
generic edge-day sampling accepts otherwise-valid graph edges without
experiment-specific topology restrictions.

**Status:** complete

**Depends on:** none

**Scope:**

- Delete the static-bias configuration and provider modules and remove their
  package-root exports.
- Delete the specialized forecast evaluator and remove its package export.
- Remove semantic-echelon constants, construction, validation, and public
  access from `LeadTimeModule`.
- Preserve generic resolved edge moments, support, and edge-day sampling.
- Remove provider-, wrapper-, and static-treatment-specific tests and replace
  semantic-echelon assertions with topology-independent edge-day coverage.

**Out of scope:**

- Removing the generic `LeadTimeForecaster` protocol, forecast state, forecast
  rollout path, dynamic forecast policy, or named random streams.
- Replacing the removed provider inside this repository.
- Changing lead-time probability, projection, support, or sampling frequency.

**Required reads:**

- `inventory-lab/src/config/lead_time_forecast.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/lead_time_forecast.py`
- `inventory-lab/src/sim/__init__.py`
- `inventory-lab/src/evaluation/forecast.py`
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/tests/unit/test_lead_time.py`
- `inventory-lab/tests/unit/test_lead_time_forecast.py`
- `inventory-lab/tests/unit/test_forecast_evaluation_api.py`
- `inventory-lab/tests/regression/test_static_forecast_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/src/config/lead_time_forecast.py` (delete)
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/sim/lead_time_forecast.py` (delete)
- `inventory-lab/src/sim/__init__.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/evaluation/forecast.py` (delete)
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/tests/unit/test_lead_time_forecast.py` (delete)
- `inventory-lab/tests/unit/test_lead_time.py`
- `inventory-lab/tests/unit/test_forecast_evaluation_api.py` (delete)
- `inventory-lab/tests/unit/test_forecast_monte_carlo_api.py` (create)
- `inventory-lab/tests/regression/test_static_forecast_evaluation.py` (delete)
- `plans/remove-forecast-ss-evaluation.md` phase bookkeeping

**Implementation order:**

1. Delete `inventory-lab/src/config/lead_time_forecast.py` and remove its import
   and `__all__` entry from `inventory-lab/src/config/__init__.py`.
2. Delete `inventory-lab/src/sim/lead_time_forecast.py` and remove its import and
   `__all__` entry from `inventory-lab/src/sim/__init__.py`.
3. Delete `inventory-lab/src/evaluation/forecast.py` and remove its import and
   `__all__` entry from `inventory-lab/src/evaluation/__init__.py`.
4. Delete `test_lead_time_forecast.py` and
   `test_static_forecast_evaluation.py`. Migrate the generic custom-forecaster
   through Monte Carlo test from `test_forecast_evaluation_api.py` into a new
   `test_forecast_monte_carlo_api.py`, then delete the wrapper-specific source
   test. The migrated test must use a plain callable policy, a test-only
   `LeadTimeForecaster`, and no removed config, provider, or evaluator.
5. In `LeadTimeModule`, remove the three `ECHELON_*` constants, node-type imports
   and host conversions used only for echelon classification, the
   `echelon_indices` construction and tensor, the edge-day semantic-path
   rejection, the `echelon_indices_e` property, and the constants' `__all__`
   entries.
6. Preserve `mu_e`, `sigma_e`, `clamp_min`, `clamp_max`, `sample_edge_day`, and
   both sampling scopes without changing their numeric or device behavior.
7. In `test_lead_time.py`, remove imports and assertions for semantic echelons,
   retain resolved-moment and support assertions, and replace the
   nonsemantic-path rejection test with a test that constructs and samples an
   `edge_day` module on that graph successfully while retaining one draw per
   environment/edge shared across SKUs.
8. Audit live source and tests for every deleted evaluator, config, provider,
   echelon symbol, and module path.

**Validation commands:**

```bash
test ! -e inventory-lab/src/config/lead_time_forecast.py
test ! -e inventory-lab/src/sim/lead_time_forecast.py
test ! -e inventory-lab/src/evaluation/forecast.py
test ! -e inventory-lab/tests/unit/test_lead_time_forecast.py
test ! -e inventory-lab/tests/unit/test_forecast_evaluation_api.py
test ! -e inventory-lab/tests/regression/test_static_forecast_evaluation.py
! rg -n "run_forecast_ss_evaluation|StaticMeanLeadTimeForecastConfig|StaticMeanLeadTimeForecaster|LeadTimeEchelon|ECHELON_KEYS|bias_fractions|echelon_indices_e|ECHELON_(SUPPLIER_WAREHOUSE|WAREHOUSE_DC|DC_RETAILER)|inventory_lab\.(evaluation\.forecast|(config|sim)\.lead_time_forecast)" inventory-lab/src inventory-lab/tests
uv run --directory inventory-lab python -m ruff check src/config src/sim/lead_time.py src/sim/__init__.py src/evaluation/__init__.py tests/unit/test_lead_time.py
uv run --directory inventory-lab python -m ruff check tests/unit/test_forecast_monte_carlo_api.py
uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_lead_time.py tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_rollout_forecast.py tests/unit/test_rollout_randomness.py tests/unit/test_sim_state.py tests/unit/test_forecast_ss_policy.py -q -p no:cacheprovider
```

**Acceptance checks:**

- [ ] The static-bias config/provider and specialized evaluator modules and all
      three package exports are absent.
- [ ] Their provider-, wrapper-, and treatment-specific test modules are absent.
- [ ] Generic custom-forecaster-through-Monte-Carlo coverage exists in
      `test_forecast_monte_carlo_api.py` at the Phase 0 checkpoint.
- [ ] Live source and tests contain no static-bias config/provider or semantic
      echelon symbol or module-path references.
- [ ] `LeadTimeModule` retains resolved edge moments and inclusive support but
      no longer computes or exposes semantic echelon indices.
- [ ] `edge_day` sampling succeeds on otherwise-valid graphs containing paths
      outside supplier-to-warehouse, warehouse-to-DC, and DC-to-retailer.
- [ ] Edge-day draws remain per environment/edge, shared across SKUs, projected
      and clipped to support, reproducible by generator, and device-correct.

**Review focus:**

- Confirm all imports remain healthy after the coupled config, provider, and
  evaluator deletions. Verify arbitrary-edge support is broadened without
  changing the actual lead-time distribution, random draw count, tensor shapes,
  projection, clipping, or legacy `edge_sku_day` behavior.

## Phase 1 - Expose generic experiment components

**Goal:** Installed-package consumers can resolve one authoritative graph,
device, module set, and initial-inventory function through a public generic API
without importing private helpers or duplicating simulator assembly.

**Status:** complete

**Depends on:** Phase 0 - Remove specialized forecast-bias components

**Scope:**

- Promote the existing private component dataclass and loader to a public,
  experiment-agnostic API.
- Reuse that API in environment construction and Monte Carlo's internally
  compiled-graph path.
- Remove live source and test imports of the former private names.

**Out of scope:**

- Adding an evaluator wrapper, policy factory, forecaster factory, treatment
  loop, persistence layer, or agent implementation.
- Packaging repository-owned experiment YAML or compiled-network CSV inputs.
- Changing graph, capacity, device, simulator-module, or initial-inventory
  semantics.

**Required reads:**

- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/__init__.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`

**Expected write surfaces:**

- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/__init__.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `plans/remove-forecast-ss-evaluation.md` phase bookkeeping

**Implementation order:**

1. Rename `_EnvComponents` to `ExperimentComponents` and
   `_load_env_components` to `load_experiment_components`. Preserve the loader's
   `experiment: str | Path | ExperimentConfig` input, keyword-only device
   override, frozen fields, component identities, device resolution, capacity
   application, consistency validation, and initial-inventory construction.
2. Export both public names from `inventory_lab.envs.factory` and
   `inventory_lab.envs`; remove the former private names rather than retaining
   aliases.
3. Update `make_vec_env` and internal tests/helpers to call the public loader.
4. In `run_monte_carlo_evaluation`, use `load_experiment_components` when no
   graph is supplied, consuming its resolved experiment, graph, device, cost,
   demand, lead-time, and initial-inventory components. Preserve the existing
   supplied-graph contract and avoid a second capacity-application
   implementation.
5. Extend `test_env_factory.py` to assert the public exports, exact loader
   signature, frozen result fields, explicit device override, consistency
   validation, and runtime supplier-capacity application.
6. Update evaluation and tracking regression helpers to import only the public
   loader and confirm existing Monte Carlo and environment behavior remains
   unchanged.

**Validation commands:**

```bash
! rg -n "\b(_EnvComponents|_load_env_components)\b" inventory-lab/src inventory-lab/tests
uv run --directory inventory-lab python -m ruff check src/envs src/evaluation/monte_carlo.py tests/unit/test_env_factory.py tests/regression/test_evaluation.py tests/regression/test_tracking.py
uv run --directory inventory-lab python -m pytest tests/unit/test_env_factory.py tests/regression/test_evaluation.py tests/regression/test_tracking.py::TestBaselineTracking::test_baseline_produces_tensorboard_events -q -p no:cacheprovider
```

**Acceptance checks:**

- [ ] `ExperimentComponents` and `load_experiment_components` are importable
      from `inventory_lab.envs` in an installed package.
- [ ] The public loader returns the resolved experiment, graph, device, cost,
      demand, lead-time, and initial-inventory components from one assembly.
- [ ] Capacity application and consistency validation have one implementation
      used by environments and Monte Carlo's internally compiled-graph path.
- [ ] Live source and tests contain no former private component-loader names.
- [ ] Existing Monte Carlo supplied-graph behavior and environment factories
      remain compatible.

**Review focus:**

- Confirm the promoted API is generic simulator construction rather than an
  experiment-specific orchestration wrapper. Verify Monte Carlo does not
  compile a semantically different graph from the one exposed to an external
  policy or forecaster.

## Phase 2 - Make action metrics explicit and auditable

**Goal:** Monte Carlo accepts a backward-compatible, explicit metric-only action
selection and records enough provenance for an external agent to interpret
ordering KPIs without coupling the evaluator to policy attributes.

**Status:** pending

**Depends on:** Phase 1 - Expose generic experiment components

**Scope:**

- Add a keyword-only optional action metric mask to the general Monte Carlo API
  and remove policy-attribute introspection.
- Record the resolved metric-selection scope, count, and flat indices.
- Add generic API, physical-invariance, and paired-rollout coverage using
  test-only forecasters.

**Out of scope:**

- Restricting the simulator action space or pruning alternative routes or
  zero-demand action lines.
- Adding a topology validator whose policy is specific to one experiment.
- Removing or redesigning `ForecastSSPolicy`, `LeadTimeForecaster`, forecast
  state, forecast trajectories, or common-random-number provenance.

**Required reads:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/policies/forecast_ss.py`
- `inventory-lab/tests/unit/test_forecast_monte_carlo_api.py`
- `inventory-lab/tests/unit/test_forecast_ss_policy.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`

**Expected write surfaces:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/unit/test_forecast_monte_carlo_api.py`
- `inventory-lab/tests/unit/test_forecast_ss_policy.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py` (create)
- `plans/remove-forecast-ss-evaluation.md` phase bookkeeping

**Implementation order:**

1. Preserve the existing `lead_time_forecaster` parameter's position, kind, and
   default. Add `*, action_metric_mask: Tensor | None = None` after it, document
   the mask as a metric-only selector, and forward the caller-supplied value
   unchanged to every `run_rollout` call.
2. Remove the conditional `getattr(policy, "active_action_mask", None)` logic.
   Do not inspect any policy attribute; `None` must select all compiled action
   lines.
3. After graph and device resolution and before `_build_episode_plan` or any
   distributed sharding, validate a non-`None` mask as Boolean, exact shape
   `(graph.num_actions,)`, and resident on the resolved simulator device. Permit
   an all-False mask. Resolve the metadata selection once at this boundary;
   retain `run_rollout` validation for its direct public callers.
4. Add these exact fields to
   `MonteCarloResult.metadata`: `action_metric_scope` equal to `all_eligible` or
   `explicit`, `action_metric_count` as an integer, and
   `action_metric_indices` as sorted integer flat-action indices. Build them
   from the boundary-validated selection so their values are independent of
   local episode assignment.
5. Extend `test_forecast_monte_carlo_api.py` to assert that every pre-existing
   parameter is unchanged, the new mask is keyword-only with a `None` default,
   a plain callable policy requires no attributes, and both default and
   explicit metadata schemas are exact. Cover invalid dtype, shape, and device;
   an all-False explicit mask; and metadata resolution before episode sharding.
6. Add a seeded test proving two evaluations that differ only in metric mask
   have identical actions, shipments, inventory, costs, rewards, fill rate, and
   service level while only request/acceptance/binding accumulators and derived
   ordering KPIs may differ.
7. Create `test_forecast_monte_carlo_pairing.py`. Use two test-only constant or
   state-derived forecasters—not bias fractions or a replacement static-bias
   helper—and the public component loader to call Monte Carlo with one resolved
   component set, `ForecastSSPolicy`, its explicitly supplied active mask, and
   trajectories enabled.
8. Preserve paired-run assertions for episode identity, demand and actual
   lead-time draws, responsive forecasts/actions, named-stream provenance,
   metric-mask provenance, absence of a forecast-noise stream, and absence of
   filesystem writes. Migrate the deleted regression's requested-order-frequency
   assertion so the explicit `ForecastSSPolicy.active_action_mask` produces the
   same active-line denominator previously selected implicitly.
9. Extend `ForecastSSPolicy` coverage to prove its active mask equals its active
   primary-action indices and that `inactive_primary_count` reports
   zero-downstream-demand primary lines without treating non-primary eligible
   routes as invalid simulator actions.

**Validation commands:**

```bash
! rg -n "getattr\(policy, [\"']active_action_mask[\"']" inventory-lab/src/evaluation/monte_carlo.py
uv run --directory inventory-lab python -m ruff check src/evaluation/monte_carlo.py tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_forecast_ss_policy.py tests/regression/test_forecast_monte_carlo_pairing.py
uv run --directory inventory-lab python -m pytest tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_forecast_ss_policy.py tests/unit/test_rollout_forecast.py tests/unit/test_rollout_randomness.py tests/regression/test_forecast_monte_carlo_pairing.py -q -p no:cacheprovider
```

**Acceptance checks:**

- [ ] Existing Monte Carlo positional calls retain their parameter mapping; the
      new mask can be passed only by keyword.
- [ ] Monte Carlo forwards only the caller-supplied mask and never introspects
      the policy.
- [ ] `None` records all eligible action indices, while an explicit mask records
      exactly its selected indices and count.
- [ ] Invalid explicit masks fail before episode sharding; an all-False mask is
      accepted and records explicit scope, zero count, and no indices.
- [ ] Metric-selection metadata is resolved independently of local episode
      assignment and is therefore identical on every distributed rank.
- [ ] Changing only the metric mask cannot change physical trajectories, costs,
      rewards, fill rate, or service level.
- [ ] A plain callable `SimState -> Tensor` policy runs with and without a mask.
- [ ] Dynamic `ForecastSSPolicy` behavior, action-set diagnostics, explicit-mask
      ordering metrics, and generic paired randomness remain directly covered.
- [ ] Supplying `ForecastSSPolicy.active_action_mask` explicitly preserves the
      active-line denominator and ordering-frequency semantics that the removed
      implicit policy-attribute lookup provided.

**Review focus:**

- Confirm the mask is metric-accounting-only and cannot conceal or change
  simulator feasibility. Confirm inactive policy lines are reported for
  agent-level validation while the generic simulator retains every compiled
  eligible action.

## Phase 3 - Verify installed orchestration and public documentation

**Goal:** A wheel-installed external consumer can resolve generic components,
inject a policy and forecaster, run Monte Carlo with an auditable metric mask,
and follow public documentation that contains no experiment-specific wrapper.

**Status:** pending

**Depends on:** Phase 2 - Make action metrics explicit and auditable

**Scope:**

- Remove the static-bias cookbook and specialized evaluator from both READMEs.
- Retain concise documentation for the public component resolver, modular
  policies, custom forecasters, explicit metric masks, and dynamic
  `ForecastSSPolicy`.
- Add one isolated installed-wheel smoke test for the complete public boundary.
- Audit all live code, tests, examples, configs, skills, fixtures, and public
  documents for deleted symbols and module paths.

**Out of scope:**

- Adding removal, compatibility, migration, or deprecation prose to public
  documentation.
- Adding a replacement experiment tutorial or agent implementation.
- Packaging maintained repository scenarios or downloading dependencies during
  the installed-wheel smoke test.
- Deleting generic forecast concepts from research/reference material.

**Required reads:**

- `README.md`
- `inventory-lab/README.md`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/sim/__init__.py`
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/policies/forecast_ss.py`
- `pyproject.toml`
- `inventory-lab/pyproject.toml`

**Expected write surfaces:**

- `README.md`
- `inventory-lab/README.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/regression/test_installed_agent_orchestration.py` (create)
- `plans/remove-forecast-ss-evaluation.md` phase bookkeeping

**Implementation order:**

1. Remove the specialized evaluator entry and paired static-bias treatment
   cookbook from the root README without adding a removal notice.
2. Correct the GitHub install commands in `README.md` and
   `inventory-lab/AGENTS.md` to target
   `git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab`,
   including the `torchrl` extra form. Do not add root-project packaging or
   change dependency metadata.
3. Replace the removed cookbook with concise generic guidance: consumers
   provide experiment YAML, referenced component YAML, compute config, and
   compiled-network CSV assets; resolve them with
   `load_experiment(..., base_dir=...)` when needed; call
   `load_experiment_components`; construct any callable state-to-action policy
   and optional `LeadTimeForecaster`; and call `run_monte_carlo_evaluation` with
   an explicit `action_metric_mask` when ordering KPIs should cover only a
   selected action subset.
4. Explain that the action metric mask changes only request, acceptance, and
   binding metrics. `None` selects every eligible action;
   `ForecastSSPolicy.active_action_mask` selects its positive-demand primary
   actions; alternative routes remain valid; and an agent may treat
   `inactive_primary_count > 0` as a warning or error according to its own
   experiment contract.
5. Apply the same generic contract to `inventory-lab/README.md`. It may name
   `ForecastSSPolicy` but must not include a static-bias provider, treatment
   matrix, or copied orchestration helper.
6. Create `test_installed_agent_orchestration.py`, marked `smoke`. In a pytest
   temporary directory, create a temporary local Git repository containing the
   root `pyproject.toml` plus the current package build inputs
   `inventory-lab/pyproject.toml`, `inventory-lab/README.md`, and
   `inventory-lab/src/`, then commit that bounded snapshot. Create a virtual
   environment with system site packages and install offline with
   `--no-deps --no-build-isolation` through a
   `git+file://...#subdirectory=inventory-lab` requirement. Copy a maintained
   small experiment/config/network fixture into a separate external consumer
   directory, and run a subprocess from that directory with source-tree import
   paths removed.
7. In that subprocess, assert `inventory_lab` resolves from the temporary
   environment; load the external config assets; call only public
   `ExperimentComponents`/`load_experiment_components`, policy, forecaster, and
   Monte Carlo imports; run one CPU episode with an explicit metric mask; and
   verify forecast trajectory capture, result type, and exact action-metric
   metadata fields. Also assert the installed public surface exposes the
   external-forecaster reconstruction primitives: graph `edge_src`, `edge_dst`,
   and `node_types`; public node-type constants; and lead-time `mu_e`,
   `sigma_e`, `clamp_min`, and `clamp_max`. Do not recreate bias fractions,
   echelon treatment labels, or the removed provider in the smoke.
8. Audit `README.md`, `inventory-lab/`, `agent/`, `docs/`, `skills/`, and
   `workspace/` for every deleted symbol and module path. Generic prose uses of
   forecasts or statistical bias are not stale references and remain unchanged.
9. If an exact deleted-symbol occurrence appears outside the listed write
   surfaces, stop and record a write-surface exception before editing it.

**Validation commands:**

```bash
! rg -n "run_forecast_ss_evaluation|StaticMeanLeadTimeForecastConfig|StaticMeanLeadTimeForecaster|LeadTimeEchelon|ECHELON_KEYS|bias_fractions|echelon_indices_e|ECHELON_(SUPPLIER_WAREHOUSE|WAREHOUSE_DC|DC_RETAILER)|inventory_lab\.(evaluation\.forecast|config\.lead_time_forecast|sim\.lead_time_forecast)" README.md inventory-lab agent docs skills workspace --glob '*.{py,md,yaml,yml,json,jsonl,toml}'
! rg -n "\b(_EnvComponents|_load_env_components)\b" inventory-lab/src inventory-lab/tests
rg -n -F "#subdirectory=inventory-lab" README.md inventory-lab/AGENTS.md
uv run --directory inventory-lab python -m pytest tests/regression/test_installed_agent_orchestration.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Neither README advertises, imports, demonstrates, or explains the removed
      evaluator, static-bias config/provider, semantic echelon helper, or
      treatment loop.
- [ ] Retained documentation accurately describes modular callable policies,
      public component resolution, custom forecaster injection, metric-only
      action masks, external config ownership, and dynamic `ForecastSSPolicy`
      without recreating orchestration code.
- [ ] The isolated wheel smoke imports no source-tree package, downloads no
      dependency, installs through the documented VCS subdirectory form, uses
      only public package APIs, and completes one forecast-aware CPU evaluation
      from externally owned config assets.
- [ ] Both documented GitHub install commands target
      `#subdirectory=inventory-lab`; no root-project packaging metadata is added.
- [ ] The installed public surface exposes graph topology, public node-type
      constants, and resolved lead-time moments/support required by an external
      forecaster without exposing semantic echelon indices.
- [ ] The smoke result records the exact metric-selection scope, count, and
      indices and captures policy-visible forecast trajectories.
- [ ] No live surface outside `plans/` contains a deleted symbol or module path.
- [ ] Generic forecast concepts in research and assistant reference material
      remain intact.
- [ ] Ruff, Mypy, and whitespace validation pass.

**Review focus:**

- Confirm only `plans/remove-forecast-ss-evaluation.md`, its run ledger, and
  `plans/removed-functionality.md` retain the removed names for durable history.
  Confirm public guidance and the installed-wheel smoke expose only generic
  construction and extension contracts rather than an experiment-specific
  workflow or a private-source dependency.

## Final Validation Commands

Run from the repository root after all phases and their independent reviews are
complete:

```bash
test ! -e inventory-lab/src/config/lead_time_forecast.py
test ! -e inventory-lab/src/sim/lead_time_forecast.py
test ! -e inventory-lab/src/evaluation/forecast.py
test ! -e inventory-lab/tests/unit/test_lead_time_forecast.py
test ! -e inventory-lab/tests/unit/test_forecast_evaluation_api.py
test ! -e inventory-lab/tests/regression/test_static_forecast_evaluation.py
! rg -n "run_forecast_ss_evaluation|StaticMeanLeadTimeForecastConfig|StaticMeanLeadTimeForecaster|LeadTimeEchelon|ECHELON_KEYS|bias_fractions|echelon_indices_e|ECHELON_(SUPPLIER_WAREHOUSE|WAREHOUSE_DC|DC_RETAILER)|inventory_lab\.(evaluation\.forecast|config\.lead_time_forecast|sim\.lead_time_forecast)" README.md inventory-lab agent docs skills workspace --glob '*.{py,md,yaml,yml,json,jsonl,toml}'
! rg -n "getattr\(policy, [\"']active_action_mask[\"']" inventory-lab/src/evaluation/monte_carlo.py
! rg -n "\b(_EnvComponents|_load_env_components)\b" inventory-lab/src inventory-lab/tests
rg -n -F "#subdirectory=inventory-lab" README.md inventory-lab/AGENTS.md
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_env_factory.py tests/unit/test_lead_time.py tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_forecast_ss_policy.py tests/unit/test_rollout_forecast.py tests/unit/test_rollout_randomness.py tests/unit/test_sim_state.py tests/regression/test_forecast_monte_carlo_pairing.py tests/regression/test_installed_agent_orchestration.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
git diff --check
```
