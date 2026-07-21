# inventory-lab

Python package for multi-echelon, multi-SKU inventory simulation, environment adapters, and Monte Carlo evaluation.

See the repository-level `../README.md` for full documentation.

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
