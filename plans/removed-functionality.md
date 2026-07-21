# Removed Functionality for External Agent Migration

This file tracks experiment-specific functionality intentionally removed from
`inventory-lab`. The target owner is an external agent that orchestrates the
static lead-time percentage-bias experiment. This is a migration checklist, not
a live package contract, compatibility promise, or instruction to restore the
functionality in this repository.

Removing the library code and proving the generic installed-package boundary do
not by themselves complete the migration. Deployment of the removal remains
gated on the external owner completing the conformance checklist below against
the built package.

## Installed-Package Boundary

The repository root is a uv workspace, not the `inventory-lab` Python
distribution. External consumers install the package from the repository's
`inventory-lab/` subproject:

```bash
python -m pip install "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

Use `inventory-lab[torchrl]` in the requirement name when the TorchRL extra is
needed. Experiment YAML, referenced component YAML, compute config, and compiled
network CSV inputs remain owned by the external consumer and are not package
data.

## Static Percentage-Bias Configuration

The removed `StaticMeanLeadTimeForecastConfig` provided a strict configuration
for one experiment family:

- `kind` was exactly `static_mean`.
- `bias_fractions` contained exactly `supplier_warehouse`, `warehouse_dc`, and
  `dc_retailer`.
- Every fraction was numeric but not Boolean, finite, and strictly greater than
  `-1.0`.
- Extra fields and missing or additional echelon keys were rejected.

Agent migration checklist:

- [ ] Own the treatment configuration schema outside this repository.
- [ ] For historical reproduction, retain the exact three-echelon schema. For a
      new experiment, prefer an explicit per-edge or externally defined grouping
      rather than adding semantic echelons back to the simulator.
- [ ] Validate treatment inputs before constructing a forecast provider.

## Static Mean Lead-Time Forecaster

The removed `StaticMeanLeadTimeForecaster` implemented the experiment's
deterministic percentage-bias treatment:

1. Read resolved edge means from `LeadTimeModule.mu_e`.
2. For the historical treatment, associate edges by compiled source and
   destination node types: supplier-to-warehouse was `supplier_warehouse`,
   warehouse-to-DC was `warehouse_dc`, and DC-to-retailer was `dc_retailer`.
   Construction failed when any edge matched none or more than one of those
   mappings.
3. Compute `mean * (1 + bias_fraction)` in float64.
4. Apply `torch.round`.
5. Clamp to the inclusive `LeadTimeModule.clamp_min` and `clamp_max` support.
6. Convert to float32 and return a cloned `(B, E)` tensor for each call.

It did not read realized future lead times or use a forecast random stream.

Historical conformance examples for inclusive support `[1, 8]` are:

- mean `3.0`, fraction `0.0` -> `3.0`
- mean `3.0`, fraction `0.5` -> `4.0` (`torch.round(4.5)` uses ties-to-even)
- mean `5.0`, fraction `0.5` -> `8.0` (`7.5` rounds to `8.0`)
- mean `1.0`, fraction `-0.5` -> `1.0` (`0.5` rounds to `0.0`, then clamps)
- mean `5.0`, fraction `1.0` -> `8.0` (rounds to `10.0`, then clamps)

Agent migration checklist:

- [ ] Implement the `inventory_lab.sim.LeadTimeForecaster` protocol externally.
- [ ] Derive any echelon or treatment grouping from the public compiled graph;
      the core simulator no longer exposes treatment-specific echelon indices.
- [ ] Use the public `inventory_lab.graph` node-type constants with
      `CompiledGraph.edge_src`, `edge_dst`, and `node_types`; do not copy numeric
      enum values into the external implementation.
- [ ] For historical reproduction, index treatment values in compiled edge
      order, compute in float64 from the float32 resolved means, apply
      `torch.round` before inclusive support clamping, convert to float32, and
      return an independent cloned `(B, E)` tensor on every call.
- [ ] Reject an unmapped historical edge instead of silently assigning a
      treatment; generalized experiments may define their own explicit grouping.
- [ ] Test batch shape, dtype, device, support, and independence from realized
      actual lead times.

## High-Level Forecast Evaluation Assembly

The removed `run_forecast_ss_evaluation` convenience API accepted an
`ExperimentConfig` or experiment YAML path plus the static-bias config. It:

1. Resolved experiment components and device.
2. Constructed `ForecastSSPolicy` from the graph, demand sampler, and cost
   module.
3. Constructed the static mean forecaster from the lead-time module.
4. Called `run_monte_carlo_evaluation` with the resolved graph and device.
5. Forwarded trajectory retention, rollout retention, and node/SKU record
   options.
6. Returned `MonteCarloResult` without writing files.

Agent migration checklist:

- [ ] Own the experiment YAML, every referenced component YAML, compute config,
      and compiled-network CSV input outside the installed package; maintained
      repository scenarios are not package data.
- [ ] Call `inventory_lab.config.load_experiment(..., base_dir=...)` when the
      consumer config tree is not discoverable from an ancestor
      `pyproject.toml`.
- [ ] Call the public `inventory_lab.envs.load_experiment_components` API and
      use its `ExperimentComponents` result. Do not import private factory names
      or reproduce device resolution, capacity application, consistency
      validation, module construction, or initial-inventory construction.
- [ ] Construct `ForecastSSPolicy` or another callable state-to-action policy.
- [ ] Construct the external forecaster and call
      `run_monte_carlo_evaluation(..., lead_time_forecaster=...,
      action_metric_mask=...)` with the resolved experiment, graph, and device.
- [ ] Pass `action_metric_mask` explicitly when KPI accounting should cover only
      selected actions.
- [ ] Keep persistence and artifact paths under agent/orchestrator ownership.

## Action Space and Metric Selection

The simulator action space contains every compiled eligible `(edge, SKU)` pair.
That set may legitimately include alternative inbound routes that a particular
policy does not select and product/route capabilities that a particular demand
scenario leaves dormant. `ForecastSSPolicy` selects one primary inbound action
per serviceable node/SKU and marks it active only when rolled-up downstream
demand is positive.

`action_metric_mask` is metric-accounting-only. It selects the action lines
included in request, acceptance, and constraint-binding accumulators and their
derived ordering KPIs. It never changes policy output, feasibility, rationing,
transitions, costs, rewards, fill rate, or service level. `None` includes every
eligible action.

The old forecast-aware Monte Carlo path implicitly read
`policy.active_action_mask`. The retained generic API does not inspect policy
attributes. Passing `ForecastSSPolicy.active_action_mask` explicitly preserves
the previous active-line denominator and ordering-frequency semantics; omitting
it intentionally changes the scope to every eligible action.

Every `MonteCarloResult.metadata` records:

- `action_metric_scope`: exactly `all_eligible` or `explicit`
- `action_metric_count`: selected flat-action count
- `action_metric_indices`: sorted selected flat-action indices

Agent migration checklist:

- [ ] Pass `ForecastSSPolicy.active_action_mask` when ordering KPIs should use
      that policy's positive-demand primary decision set.
- [ ] Require an explicit mask to be Boolean, shape
      `(graph.num_actions,)`, and on the resolved simulator device. An all-False
      explicit mask is valid and records zero selected actions.
- [ ] Inspect `active_action_count` and `inactive_primary_count` before a run.
      Treat an inactive primary line as an error only when the external
      experiment contract requires every primary node/SKU to have positive
      downstream demand.
- [ ] Do not classify non-primary eligible routes as invalid merely because
      `ForecastSSPolicy` does not use them; another policy may control them.
- [ ] Persist the metric-selection metadata with treatment results and require
      paired treatments to use identical selection metadata.

## Static Treatment Enumeration and Pairing

The removed documentation and regression demonstrated baseline and biased
treatments, assigned treatment identifiers, ran each treatment in memory, and
paired results using common random numbers.

Relevant retained episode provenance includes:

- `episode_id`
- `master_seed`
- `rollout_group_seed`
- `rank` and `world_size`
- `batch_row` and `batch_cycle`
- `rollout_batch_size`
- `demand_seed`
- `actual_lead_time_seed`
- randomness contract version and scope

There is intentionally no forecast-noise stream for deterministic treatments.

Agent migration checklist:

- [ ] Own the treatment matrix, labels, and iteration order.
- [ ] Hold experiment seeds, topology, and rollout batch size constant for
      paired comparisons.
- [ ] Hold `action_metric_scope`, `action_metric_count`, and
      `action_metric_indices` constant for paired KPI comparisons.
- [ ] Verify paired demand and actual lead-time trajectories or provenance.
- [ ] Verify treatments change policy-visible forecasts and policy decisions.
- [ ] Own tabulation, statistical analysis, figures, reports, and persistence.

## External Owner Conformance Gate

Complete this gate in the external agent project before deploying a package
version that removes the specialized library code:

- [ ] Install the candidate package through the documented
      `#subdirectory=inventory-lab` VCS requirement without importing from a
      source checkout.
- [ ] Validate the exact historical three-echelon configuration rules when
      historical reproduction is required.
- [ ] Validate edge classification, float64 arithmetic, ties-to-even rounding,
      inclusive support clamping, float32 output, batch shape, device, and
      independent returned tensors.
- [ ] Run at least one baseline and one nonzero-bias treatment through the
      external forecaster, `ForecastSSPolicy`, and
      `run_monte_carlo_evaluation` with the active action mask supplied
      explicitly.
- [ ] Compare those treatments with the pre-removal `run_base` recorded in
      `plans/remove-forecast-ss-evaluation.run.json` for forecasts, actions,
      demand and actual-lead-time pairing, physical trajectories, costs,
      service KPIs, ordering KPIs, and metric-selection metadata.
- [ ] Verify the external agent owns treatment enumeration, labels,
      persistence, reports, and artifact paths and does not duplicate simulator
      transitions, sampling, feasibility, cost, or KPI logic.

## Core Capabilities That Remain Available

The migration should build on these retained generic contracts rather than
copying simulator behavior:

- `inventory_lab.sim.LeadTimeForecaster`
- `inventory_lab.envs.ExperimentComponents`
- `inventory_lab.envs.load_experiment_components`
- `SimState.lead_time_forecast`
- forecast validation and forecaster-before-policy rollout ordering
- forecast trajectory capture
- `inventory_lab.policies.ForecastSSPolicy`
- dynamic per-call and per-batch calculation of `s` and `S`
- `run_monte_carlo_evaluation`
- explicit `action_metric_mask`
- action-metric scope/count/index provenance
- generic `LeadTimeModule.mu_e`, `sigma_e`, `clamp_min`, and `clamp_max`
- named demand and actual-lead-time streams and pairing provenance

The external agent must call these APIs; it must not duplicate transition,
actual lead-time sampling, demand sampling, costs, KPI, or inventory-state
semantics.
