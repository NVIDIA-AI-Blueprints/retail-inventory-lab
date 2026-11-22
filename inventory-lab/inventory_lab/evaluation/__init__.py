# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation: Monte Carlo runner, KPI reporting, and experiment manifests."""

from inventory_lab.evaluation.bundle import (
    PolicyBundleManifest,
    PolicyObservation,
    PortablePolicy,
    verify_policy_bundle,
)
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
from inventory_lab.evaluation.portable import evaluate_policy_bundle
from inventory_lab.evaluation.reporting import (
    print_summary_table,
    save_results,
)

__all__ = [
    "ExperimentManifest",
    "MonteCarloResult",
    "PolicyBundleManifest",
    "PolicyObservation",
    "PortablePolicy",
    "build_scenario_manifest",
    "episode_records_from_kpi_batch_row",
    "evaluate_policy_bundle",
    "print_summary_table",
    "run_monte_carlo_evaluation",
    "run_scenario_evaluation",
    "save_results",
    "verify_policy_bundle",
]
