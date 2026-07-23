# inventory-lab

Python package for multi-echelon, multi-SKU inventory simulation, environment adapters, and Monte Carlo evaluation.

See the repository-level `../README.md` for full documentation.

## Agent-owned matched treatments

From a checkout containing both workspace projects, an external agent can use
the repository-local generic worker at
`agent/src/skills/experiment-workflow/scripts/run_treatment.py`. Each worker
process executes exactly one treatment. A reviewed, trusted local
`FILE:CALLABLE` driver receives resolved `ExperimentComponents` and an opaque
JSON parameter object, then returns a runtime policy, optional lead-time
forecaster, optional action-metric mask, and JSON metadata.

The worker accepts `--experiment`, optional `--base-dir`, `--driver`,
`--treatment-id`, `--parameters-json`, and either an absent `--output-dir` for
execution or `--validate-only`. It preserves config-owned devices, seeds,
episode assignment, horizon, measurement window, costs, and KPIs. A successful
run uses Inventory Lab's native result layout and adds `manifest.json` with the
worker contract version and attributable treatment details.

The agent owns treatment enumeration, monitoring, new-directory retries,
pairing validation, analysis, and reporting. Forecaster-aware comparisons
require identical named demand and actual-lead-time stream provenance.
Policy-only comparisons instead require identical config snapshots, episode
IDs, master and rollout seeds, device class, horizon, and measured window, and
must not claim named-stream evidence. This trusted-local workflow is a POC; it
does not provide sandboxing, scheduling, automatic retries, remote artifacts,
or production packaging guarantees. See the repository
[`worker-contract.md`](../agent/src/skills/experiment-workflow/references/worker-contract.md)
for exact CLI and artifact schemas.

## Forecast-aware evaluation

An external consumer owns its experiment YAML, referenced component YAML,
compute config, compiled-network CSV inputs, and result persistence. Use
`inventory_lab.config.load_experiment(path, base_dir=consumer_root)` when the
consumer's config root cannot be discovered automatically, then call the public
`inventory_lab.envs.load_experiment_components` API to resolve one consistent
`ExperimentComponents` assembly.

`inventory_lab.evaluation.run_monte_carlo_evaluation` accepts any callable that
maps `SimState` to a simulator-compatible dense action tensor. An optional
custom provider can implement `inventory_lab.sim.LeadTimeForecaster` and be
passed with `lead_time_forecaster=`. `inventory_lab.policies.ForecastSSPolicy`
is a dynamic forecast-aware callable: it recomputes both `(s, S)` thresholds
from the current forecast on every invocation and for every batch row.

Use `action_metric_mask=` explicitly when ordering KPIs should cover a selected
action subset. `None` includes every eligible action;
`ForecastSSPolicy.active_action_mask` selects its positive-demand primary
actions. The mask changes only request, acceptance, and constraint-binding
metrics. It does not alter actions, feasibility, transitions, costs, rewards,
fill rate, or service level, and alternative eligible routes remain valid.
Consumers may interpret `ForecastSSPolicy.inactive_primary_count > 0` according
to their own experiment contract.
