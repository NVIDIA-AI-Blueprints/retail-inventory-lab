"""Evaluation: Monte Carlo runner, KPI reporting, and experiment manifests."""

from inventory_lab.evaluation.manifest import (
    ExperimentManifest,
    build_manifest,
    build_scenario_manifest,
)
from inventory_lab.evaluation.monte_carlo import (
    MonteCarloResult,
    episode_records_from_kpi_batch_row,
    run_monte_carlo_evaluation,
    run_scenario_evaluation,
)
from inventory_lab.evaluation.reporting import (
    log_to_tensorboard,
    print_summary_table,
    save_results,
)
from inventory_lab.evaluation.runner import (
    ObservationConfigFactory,
    PolicyEvaluationConfig,
    PolicyFactory,
    add_policy_evaluation_args,
    policy_evaluation_config_from_args,
    run_policy_evaluation,
)

__all__ = [
    "ExperimentManifest",
    "MonteCarloResult",
    "ObservationConfigFactory",
    "PolicyEvaluationConfig",
    "PolicyFactory",
    "add_policy_evaluation_args",
    "build_manifest",
    "build_scenario_manifest",
    "episode_records_from_kpi_batch_row",
    "log_to_tensorboard",
    "policy_evaluation_config_from_args",
    "print_summary_table",
    "run_monte_carlo_evaluation",
    "run_policy_evaluation",
    "run_scenario_evaluation",
    "save_results",
]
