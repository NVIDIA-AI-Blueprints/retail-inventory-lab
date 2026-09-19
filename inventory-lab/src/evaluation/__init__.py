"""Evaluation: Monte Carlo runner, KPI reporting, and experiment manifests."""

from inventory_lab.evaluation.manifest import (
    ExperimentManifest,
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

__all__ = [
    "ExperimentManifest",
    "MonteCarloResult",
    "build_scenario_manifest",
    "episode_records_from_kpi_batch_row",
    "log_to_tensorboard",
    "print_summary_table",
    "run_monte_carlo_evaluation",
    "run_scenario_evaluation",
    "save_results",
]
