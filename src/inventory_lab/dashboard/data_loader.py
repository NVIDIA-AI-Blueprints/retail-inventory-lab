"""Load and validate serialized evaluation artifacts from disk.

Expected directory layout::

    <results_dir>/
        summary.json
        episodes.parquet
        node_sku_kpis.parquet
        trajectories/          (optional)
            inventory.pt
            demand.pt
            lost_sales.pt
            costs.pt
            actions.pt
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

_log = logging.getLogger(__name__)

_REQUIRED_FILES = ("summary.json", "episodes.parquet", "node_sku_kpis.parquet")


class ArtifactValidationError(Exception):
    """Raised when the artifact directory is missing required files."""


@dataclass
class DashboardData:
    """Cached evaluation artifacts for the dashboard."""

    results_dir: Path
    summary: dict[str, Any] = field(default_factory=dict)
    episodes: pd.DataFrame = field(default_factory=pd.DataFrame)
    node_sku_kpis: pd.DataFrame = field(default_factory=pd.DataFrame)
    trajectories: dict[str, Any] = field(default_factory=dict)
    has_trajectories: bool = False
    node_labels_by_idx: list[str] = field(default_factory=list)
    node_display_labels_by_idx: list[str] = field(default_factory=list)
    sku_ids_by_idx: list[int] = field(default_factory=list)
    serviceable_sku_ids_by_node: dict[str, list[int]] = field(default_factory=dict)
    retailer_node_indices: list[int] = field(default_factory=list)
    edge_labels_by_idx: list[str] = field(default_factory=list)
    graph_nodes: list[dict[str, Any]] = field(default_factory=list)
    graph_edges: list[dict[str, Any]] = field(default_factory=list)
    retailer_demand: list[dict[str, Any]] = field(default_factory=list)


def format_node_display_name(name: str) -> str:
    """Convert canonical node labels into UI-friendly display text.

    Examples
    --------
    warehouse_0 -> Warehouse 0
    retailer_1 -> Retailer 1
    """
    clean = str(name).strip()
    if clean == "":
        return clean

    norm = clean.replace("-", "_")
    parts = [p for p in norm.split("_") if p != ""]
    if len(parts) >= 2 and parts[-1].isdigit():
        prefix = " ".join(parts[:-1]).title()
        return f"{prefix} {parts[-1]}"

    return norm.replace("_", " ").title()


def validate_artifact_dir(results_dir: str | Path) -> Path:
    """Validate that the results directory contains required artifacts.

    Raises
    ------
    ArtifactValidationError
        If required files are missing.
    """
    path = Path(results_dir)
    if not path.is_dir():
        raise ArtifactValidationError(f"Results directory does not exist: {path}")

    missing = [f for f in _REQUIRED_FILES if not (path / f).exists()]
    if missing:
        raise ArtifactValidationError(
            f"Missing required artifacts in {path}: {', '.join(missing)}"
        )
    return path


def load_artifacts(results_dir: str | Path) -> DashboardData:
    """Load all evaluation artifacts from a validated directory.

    Parameters
    ----------
    results_dir:
        Path to the results directory containing summary.json, episodes.parquet, etc.

    Returns
    -------
    DashboardData
        Cached data ready for dashboard consumption.
    """
    path = validate_artifact_dir(results_dir)

    # summary.json
    with open(path / "summary.json") as f:
        summary = json.load(f)

    # episodes.parquet
    episodes = pd.read_parquet(path / "episodes.parquet")

    # node_sku_kpis.parquet
    node_sku_kpis = pd.read_parquet(path / "node_sku_kpis.parquet")

    # trajectories (optional)
    trajectories: dict[str, Any] = {}
    has_trajectories = False
    traj_dir = path / "trajectories"
    if traj_dir.is_dir():
        import torch

        for pt_file in sorted(traj_dir.glob("*.pt")):
            key = pt_file.stem
            trajectories[key] = torch.load(
                pt_file, weights_only=True, map_location="cpu"
            )
            has_trajectories = True

    node_labels_by_idx, node_display_labels_by_idx = _resolve_node_labels(
        summary=summary,
        node_sku_kpis=node_sku_kpis,
    )

    sku_ids_raw = summary.get("sku_ids_by_idx", [])
    sku_ids_by_idx = [int(x) for x in sku_ids_raw] if sku_ids_raw else []

    serviceable_raw = summary.get("serviceable_sku_ids_by_node", {})
    serviceable_sku_ids_by_node: dict[str, list[int]] = {
        str(k): [int(x) for x in v] for k, v in serviceable_raw.items()
    }

    retailer_raw = summary.get("retailer_node_indices", [])
    retailer_node_indices = [int(x) for x in retailer_raw] if retailer_raw else []

    edge_labels_raw = summary.get("edge_labels_by_idx", [])
    edge_labels_by_idx = [str(x) for x in edge_labels_raw] if edge_labels_raw else []

    graph_nodes: list[dict[str, Any]] = summary.get("graph_nodes", [])
    graph_edges: list[dict[str, Any]] = summary.get("graph_edges", [])
    retailer_demand: list[dict[str, Any]] = summary.get("retailer_demand", [])

    data = DashboardData(
        results_dir=path,
        summary=summary,
        episodes=episodes,
        node_sku_kpis=node_sku_kpis,
        trajectories=trajectories,
        has_trajectories=has_trajectories,
        node_labels_by_idx=node_labels_by_idx,
        node_display_labels_by_idx=node_display_labels_by_idx,
        sku_ids_by_idx=sku_ids_by_idx,
        serviceable_sku_ids_by_node=serviceable_sku_ids_by_node,
        retailer_node_indices=retailer_node_indices,
        edge_labels_by_idx=edge_labels_by_idx,
        graph_nodes=graph_nodes,
        graph_edges=graph_edges,
        retailer_demand=retailer_demand,
    )

    _log.info(
        "Loaded artifacts from %s: %d episodes, %d node-SKU records, trajectories=%s",
        path,
        len(episodes),
        len(node_sku_kpis),
        has_trajectories,
    )
    return data


def _resolve_node_labels(
    summary: dict[str, Any],
    node_sku_kpis: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Resolve node labels with compatibility for legacy artifacts."""
    labels_raw = summary.get("node_labels_by_idx", [])
    if isinstance(labels_raw, list) and labels_raw:
        canonical = [str(x) for x in labels_raw]
        return canonical, [format_node_display_name(x) for x in canonical]

    # Legacy fallback: infer known labels from retailer-only node_sku KPI table.
    if (
        not node_sku_kpis.empty
        and "node_idx" in node_sku_kpis.columns
        and "node" in node_sku_kpis.columns
    ):
        unique_pairs = (
            node_sku_kpis[["node_idx", "node"]]
            .drop_duplicates()
            .sort_values(by="node_idx")
        )
        if not unique_pairs.empty:
            idx_to_name: dict[int, str] = {}
            for row in unique_pairs.itertuples(index=False):
                idx_to_name[int(row.node_idx)] = str(row.node)
            max_idx = max(idx_to_name.keys())
            canonical = [idx_to_name.get(i, f"node_{i}") for i in range(max_idx + 1)]
            return canonical, [format_node_display_name(x) for x in canonical]

    return [], []


# Module-level cache for dashboard data (set by app factory)
_cached_data: DashboardData | None = None


def set_cached_data(data: DashboardData) -> None:
    """Store data in the module-level cache for page callbacks."""
    global _cached_data
    _cached_data = data


def get_cached_data() -> DashboardData:
    """Retrieve cached data. Raises if not loaded yet."""
    if _cached_data is None:
        raise RuntimeError("Dashboard data not loaded. Call set_cached_data() first.")
    return _cached_data


__all__ = [
    "ArtifactValidationError",
    "DashboardData",
    "format_node_display_name",
    "get_cached_data",
    "load_artifacts",
    "set_cached_data",
    "validate_artifact_dir",
]
