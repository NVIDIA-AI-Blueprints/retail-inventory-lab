"""Evaluation: Monte Carlo runner, KPI reporting, and experiment manifests."""

from inventory_lab.evaluation.manifest import ExperimentManifest, build_manifest
from inventory_lab.evaluation.monte_carlo import MonteCarloResult, run_monte_carlo_evaluation
from inventory_lab.evaluation.reporting import (
    log_to_tensorboard,
    print_summary_table,
    save_results,
)

__all__ = [
    "ExperimentManifest",
    "MonteCarloResult",
    "build_manifest",
    "log_to_tensorboard",
    "print_summary_table",
    "run_monte_carlo_evaluation",
    "save_results",
]
