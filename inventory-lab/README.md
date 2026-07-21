# inventory-lab

Python package for multi-echelon, multi-SKU inventory simulation, environment adapters, and Monte Carlo evaluation.

See the repository-level `../README.md` for full documentation.

## Paired static lead-time forecast evaluation

An external project can install `inventory-lab`, keep its experiment YAML and
treatment labels in that project, and run paired evaluations entirely through
the installed package:

```python
from inventory_lab.config import StaticMeanLeadTimeForecastConfig
from inventory_lab.evaluation import run_forecast_ss_evaluation

treatments = {
    "baseline": StaticMeanLeadTimeForecastConfig(
        kind="static_mean",
        bias_fractions={
            "supplier_warehouse": 0.0,
            "warehouse_dc": 0.0,
            "dc_retailer": 0.0,
        },
    ),
    "upstream_plus_20pct": StaticMeanLeadTimeForecastConfig(
        kind="static_mean",
        bias_fractions={
            "supplier_warehouse": 0.2,
            "warehouse_dc": 0.0,
            "dc_retailer": 0.0,
        },
    ),
}

rows = []
for treatment_id, forecast_config in treatments.items():
    result = run_forecast_ss_evaluation(
        "/consumer/project/experiments/evaluation.yaml",
        forecast_config,
        store_trajectories=True,
    )
    rows.extend({"treatment_id": treatment_id, **record} for record in result.episode_records)
```

The external orchestrator owns treatment enumeration, labels, persistence, and
analysis. Pair treatment rows with `episode_id`, `master_seed`,
`rollout_group_seed`, `rank`, `world_size`, `batch_row`, and `batch_cycle`;
the accompanying demand and actual-lead-time seeds document the common random
numbers. The convenience function returns `MonteCarloResult` and does not write
files.

Custom forecast providers can implement
`inventory_lab.sim.LeadTimeForecaster` and be passed through the trailing
`lead_time_forecaster=` argument of
`inventory_lab.evaluation.run_monte_carlo_evaluation`.
