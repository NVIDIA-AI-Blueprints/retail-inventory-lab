# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation reporting: Rich console tables, TensorBoard logging, disk serialization.

Produces:
  - ``summary.json`` — aggregate KPI statistics
  - ``episodes.parquet`` — per-episode flat records
  - ``node_sku_kpis.parquet`` — per-episode, per-node, per-SKU breakdowns
  - ``trajectories/`` — optional per-episode trajectory files

Output directory: ``<output_dir>/<experiment_name>/<timestamp>/``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from inventory_lab.tracking.tracker import Tracker

_log = logging.getLogger(__name__)


_LOST_SALES_TRAJECTORY = "lost_" + "sales"

_EPISODE_SIGNED_INTEGER_IDENTITY_COLUMNS = (
    "episode_id",
    "seed",
    "master_seed",
    "rollout_seed",
    "rollout_group_seed",
    "demand_seed",
    "actual_lead_time_seed",
)


_TRAJECTORY_TENSOR_CONTRACT = {
    "inventory": (
        ["episode", "period", "node", "sku"],
        "inventory_units",
        "end_of_period",
    ),
    "inventory_after_arrivals": (
        ["episode", "period", "node", "sku"],
        "inventory_units",
        "post_arrivals_pre_feasibility",
    ),
    "demand": (
        ["episode", "period", "retailer_node", "sku"],
        "inventory_units",
        "demand_realization",
    ),
    _LOST_SALES_TRAJECTORY: (
        ["episode", "period", "retailer_node", "sku"],
        "inventory_units",
        "post_fulfillment",
    ),
    "costs": (
        ["episode", "period", "cost_component"],
        "currency_units",
        "post_cost_accounting",
    ),
    "actions": (
        ["episode", "period", "action"],
        "inventory_units",
        "pre_feasibility_request",
    ),
    "costs_by_node_sku": (
        ["episode", "period", "node", "sku", "cost_component"],
        "currency_units",
        "post_cost_accounting",
    ),
    "realized_inbound_shipments_by_node_sku": (
        ["episode", "period", "node", "sku"],
        "inventory_units",
        "post_feasibility_destination_aggregation",
    ),
    "lead_times": (
        ["episode", "period", "edge", "sku"],
        "periods",
        "pre_pipeline_insertion_realization",
    ),
}


def _validated_persistence_identity(result: Any, manifest: Any | None) -> dict[str, Any]:
    """Validate all identity copies before creating or writing an output path."""
    from inventory_lab.evaluation.manifest import ExecutionIdentity

    raw_identity = result.metadata.get("execution_identity")
    if not isinstance(raw_identity, Mapping):
        raise ValueError("result metadata must contain an execution_identity mapping")
    identity = ExecutionIdentity.from_mapping(raw_identity)
    if result.execution_identity != identity:
        raise ValueError("result execution identity does not match result metadata")
    if result.metadata.get("scenario_digest") != identity.source_scenario_digest:
        raise ValueError("result scenario digest does not match execution identity")
    if manifest is not None and manifest.execution_identity != identity:
        raise ValueError("manifest execution identity does not match result metadata")
    return identity.to_dict()


def save_results(
    result: Any,
    output_dir: str | Path | None = None,
    manifest: Any | None = None,
    tracker: Tracker | None = None,
) -> Path | None:
    """Serialize evaluation results to disk.

    Parameters
    ----------
    result:
        :class:`~inventory_lab.evaluation.monte_carlo.MonteCarloResult`.
    output_dir:
        Root output directory. If ``None``, skips serialization and returns ``None``.
    manifest:
        Optional :class:`~inventory_lab.evaluation.manifest.ExperimentManifest`.
        If provided, saved as ``manifest.json`` in the run directory.
    tracker:
        Optional experiment tracker.  When provided, ``summary.json`` and
        (if present) ``manifest.json`` are propagated as artifacts after
        the local writes complete.  Per-backend failures are isolated by
        :class:`~inventory_lab.tracking.tracker.CompositeTracker` so a
        broken tracking backend cannot affect local-disk persistence.
    """
    if output_dir is None:
        _log.info("No output_dir specified; skipping result serialization.")
        return None

    import pandas as pd

    execution_identity = _validated_persistence_identity(result, manifest)
    _validate_trajectories(result)
    output_dir = Path(output_dir)
    exp_name = _result_name(result)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    parent = output_dir / exp_name
    parent.mkdir(parents=True, exist_ok=True)
    suffix = 0
    while True:
        run_dir = parent / (timestamp if suffix == 0 else f"{timestamp}_{suffix}")
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            suffix += 1

    # --- summary.json ---
    summary_path = run_dir / "summary.json"
    summary_payload: dict[str, Any] = {
        "experiment_name": exp_name,
        "num_episodes": result.metadata.get("num_episodes", len(result.episode_records)),
        "num_seeds": result.metadata.get("num_seeds", 0),
        "wall_clock_seconds": result.wall_clock_seconds,
        "metrics": result.summary,
        "node_labels_by_idx": result.metadata.get("node_labels_by_idx", []),
        "sku_ids_by_idx": result.metadata.get("sku_ids_by_idx", []),
        "serviceable_sku_ids_by_node": result.metadata.get("serviceable_sku_ids_by_node", {}),
        "retailer_node_indices": result.metadata.get("retailer_node_indices", []),
        "edge_labels_by_idx": result.metadata.get("edge_labels_by_idx", []),
        "graph_nodes": result.metadata.get("graph_nodes", []),
        "graph_edges": result.metadata.get("graph_edges", []),
        "retailer_demand": result.metadata.get("retailer_demand", []),
        "policy_evaluation": result.metadata.get("policy_evaluation", {}),
        "execution_identity": execution_identity,
    }
    with open(summary_path, "w") as f:
        json.dump(summary_payload, f, indent=2, default=str)
    _log.info("Saved summary to %s", summary_path)
    if tracker is not None:
        tracker.log_artifact(summary_path)

    identity_path = run_dir / "execution_identity.json"
    with identity_path.open("w") as f:
        json.dump(execution_identity, f, indent=2)
        f.write("\n")
    _log.info("Saved execution identity to %s", identity_path)
    if tracker is not None:
        tracker.log_artifact(identity_path)

    # --- episodes.parquet ---
    # Always write so downstream analysis can load a stable artifact shape.
    if result.episode_records:
        episodes_df = pd.DataFrame(result.episode_records)
    else:
        episodes_df = pd.DataFrame(
            columns=[
                "episode_id",
                "seed",
                "master_seed",
                "rollout_seed",
                "rollout_group_seed",
                "demand_seed",
                "actual_lead_time_seed",
                "total_cost",
                "holding_cost",
                "lost_sales_cost",
                "fixed_cost",
                "variable_cost",
                "shipping_cost",
                "total_lost_units",
                "fill_rate",
                "service_level",
                "stockout_node_sku_days",
                "stockout_events",
                "inventory_turns",
            ]
        )
    for column in _EPISODE_SIGNED_INTEGER_IDENTITY_COLUMNS:
        if column in episodes_df.columns:
            episodes_df[column] = episodes_df[column].astype("int64")
    episodes_path = run_dir / "episodes.parquet"
    episodes_df.to_parquet(episodes_path, index=False)
    _log.info("Saved %d episode records to %s", len(episodes_df), episodes_path)

    # --- node_sku_kpis.parquet ---
    if result.node_sku_records:
        node_sku_df = pd.DataFrame(result.node_sku_records)
    else:
        node_sku_df = pd.DataFrame(
            columns=[
                "episode_id",
                "node",
                "node_idx",
                "sku_idx",
                "sku_id",
                "fill_rate",
                "stockout_rate",
                "cumulative_lost_sales",
                "cumulative_demand",
            ]
        )
    node_sku_path = run_dir / "node_sku_kpis.parquet"
    node_sku_df.to_parquet(node_sku_path, index=False)
    _log.info("Saved %d node-SKU records to %s", len(node_sku_df), node_sku_path)

    # --- trajectories/ (optional) ---
    _save_trajectories(result, run_dir)

    # --- manifest.json (optional) ---
    if manifest is not None:
        manifest_path = manifest.save(run_dir)
        if tracker is not None:
            tracker.log_artifact(manifest_path)

    return Path(run_dir)


def _validate_trajectories(result: Any) -> tuple[str, ...]:
    """Validate every group and dimension before any persistence side effect."""
    import torch

    from inventory_lab.sim._trajectory import TRAJECTORY_FIELDS

    selected: tuple[str, ...] | None = None
    sizes: dict[str, int] = {"cost_component": 5}
    metadata_dimensions = {
        "node": "node_labels_by_idx", "sku": "sku_ids_by_idx",
        "retailer_node": "retailer_node_indices", "edge": "edge_labels_by_idx",
    }
    for dimension, key in metadata_dimensions.items():
        labels = result.metadata.get(key)
        if labels:
            sizes[dimension] = len(labels)
    absent = False
    for rr in result.rollout_results:
        tensors = rr.trajectories
        if tensors is None:
            absent = True
            continue
        if not tensors or any(name not in TRAJECTORY_FIELDS for name in tensors):
            raise ValueError("trajectory tensors contain empty or unknown field selection")
        fields = tuple(name for name in TRAJECTORY_FIELDS if name in tensors)
        if selected is not None and fields != selected:
            raise ValueError("trajectory field selections must be identical across rollout groups")
        selected = fields
        for name in fields:
            tensor = tensors[name]
            dimensions = _TRAJECTORY_TENSOR_CONTRACT[name][0]
            if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32
                    or tensor.ndim != len(dimensions) or tensor.device.type != "cpu"):
                raise ValueError(f"trajectory tensor {name!r} must be CPU float32 with rank {len(dimensions)}")
            if tuple(tensor.shape[:2]) != (rr.num_episodes, rr.horizon):
                raise ValueError(f"trajectory tensor {name!r} episode/period shape mismatch")
            for dimension, size in zip(dimensions[1:], tensor.shape[1:], strict=True):
                if dimension in sizes and sizes[dimension] != size:
                    raise ValueError(f"trajectory tensor {name!r} inconsistent {dimension} shape")
                sizes[dimension] = size
    if selected is not None and absent:
        raise ValueError("trajectory field selections must be identical across rollout groups")
    return selected or ()


def _save_trajectories(result: Any, run_dir: Path) -> None:
    """Save validated fields in canonical order, with backward compatible schema 2."""
    import torch

    fields = _validate_trajectories(result)
    if not fields:
        return
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(exist_ok=True)
    selective = len(fields) != len(_TRAJECTORY_TENSOR_CONTRACT)
    schema: dict[str, Any] = {"schema_version": 3 if selective else 2, "tensors": []}
    if selective:
        schema["selected_fields"] = list(fields)
    for name in fields:
        tensor = torch.cat([rr.trajectories[name] for rr in result.rollout_results])
        torch.save(tensor, traj_dir / f"{name}.pt")
        dimensions, units, transition_stage = _TRAJECTORY_TENSOR_CONTRACT[name]
        schema["tensors"].append({
            "name": name, "storage_dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape), "dimensions": dimensions,
            "units": units, "transition_stage": transition_stage,
        })
    with (traj_dir / "schema.json").open("w") as f:
        json.dump(schema, f, indent=2)
        f.write("\n")
    _log.info("Saved trajectories to %s", traj_dir)


def print_summary_table(result: Any) -> None:
    """Print a Rich console table with aggregated KPI summaries.

    Parameters
    ----------
    result:
        :class:`~inventory_lab.evaluation.monte_carlo.MonteCarloResult`.
    """
    from rich.console import Console
    from rich.table import Table

    console = Console()

    # --- Header ---
    exp_name = _result_name(result)
    n_eps = len(result.episode_records)
    n_seeds = result.metadata.get("num_seeds", 0)
    wall_s = result.wall_clock_seconds

    console.print()
    console.print(
        f"[bold]Monte Carlo Evaluation:[/bold] {exp_name}",
        highlight=False,
    )
    console.print(
        f"  Episodes: {n_eps}  |  Seeds: {n_seeds}  |  Wall time: {wall_s:.1f}s",
        highlight=False,
    )
    console.print()

    # --- Summary table ---
    table = Table(title="KPI Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Mean", justify="right")
    table.add_column("Std", justify="right")
    table.add_column("Q5", justify="right")
    table.add_column("Q50", justify="right")
    table.add_column("Q95", justify="right")

    for metric, stats in result.summary.items():
        if "value" in stats:
            # Scalar metrics like var_95, cvar_95
            table.add_row(
                metric,
                _fmt(stats["value"]),
                "-",
                "-",
                "-",
                "-",
            )
        else:
            table.add_row(
                metric,
                _fmt(stats.get("mean")),
                _fmt(stats.get("std")),
                _fmt(stats.get("q0.05")),
                _fmt(stats.get("q0.5")),
                _fmt(stats.get("q0.95")),
            )

    console.print(table)
    console.print()


def log_to_tensorboard(
    result: Any,
    log_dir: str | Path,
    global_step: int = 0,
) -> None:
    """Log aggregated KPIs to TensorBoard.

    Delegates to :class:`~inventory_lab.tracking.tensorboard_tracker.TensorBoardTracker`
    for consistency with the unified tracking system.

    Parameters
    ----------
    result:
        :class:`~inventory_lab.evaluation.monte_carlo.MonteCarloResult`.
    log_dir:
        TensorBoard log directory.
    global_step:
        Step index for TensorBoard (useful for tracking across evaluations).
    """
    from inventory_lab.config.tracking import TensorBoardConfig
    from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

    tracker = TensorBoardTracker(TensorBoardConfig(log_dir=str(log_dir)))
    tracker.start_run()
    tracker.log_summary(result.summary)
    tracker.end_run()
    _log.info("Logged KPIs to TensorBoard at %s", log_dir)


def _fmt(value: float | None) -> str:
    """Format a float for table display."""
    if value is None:
        return "-"
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def _result_name(result: Any) -> str:
    reference = result.metadata.get("scenario_reference", {})
    return str(reference.get("id") or Path(reference.get("path", "scenario")).name)


__all__ = [
    "log_to_tensorboard",
    "print_summary_table",
    "save_results",
]
