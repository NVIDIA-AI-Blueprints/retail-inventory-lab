"""No-write convenience evaluation for the packaged forecast-aware policy."""

from __future__ import annotations

from pathlib import Path

from inventory_lab.config.experiment import ExperimentConfig
from inventory_lab.config.lead_time_forecast import (
    StaticMeanLeadTimeForecastConfig,
)
from inventory_lab.envs.factory import _load_env_components
from inventory_lab.evaluation.monte_carlo import (
    MonteCarloResult,
    run_monte_carlo_evaluation,
)
from inventory_lab.policies import ForecastSSPolicy
from inventory_lab.sim.lead_time_forecast import StaticMeanLeadTimeForecaster


def run_forecast_ss_evaluation(
    experiment: ExperimentConfig | str | Path,
    forecast_config: StaticMeanLeadTimeForecastConfig,
    *,
    store_trajectories: bool = False,
    retain_rollout_results: bool = True,
    include_node_sku_records: bool = True,
) -> MonteCarloResult:
    """Evaluate the packaged forecast-aware ``(s, S)`` policy in memory.

    Paths use :func:`inventory_lab.config.load_experiment` resolution through
    the normal environment-component factory. The result is returned directly;
    persistence remains an explicit external-orchestrator concern.
    """
    components = _load_env_components(experiment)
    policy = ForecastSSPolicy(
        components.graph,
        components.demand_sampler,
        components.cost_module,
    )
    forecaster = StaticMeanLeadTimeForecaster(
        forecast_config,
        components.lead_time_module,
    )
    return run_monte_carlo_evaluation(
        components.experiment,
        policy,
        store_trajectories=store_trajectories,
        graph=components.graph,
        device=components.device,
        retain_rollout_results=retain_rollout_results,
        include_node_sku_records=include_node_sku_records,
        lead_time_forecaster=forecaster,
    )


__all__ = ["run_forecast_ss_evaluation"]
