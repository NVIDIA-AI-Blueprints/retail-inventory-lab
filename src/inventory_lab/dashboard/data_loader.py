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

    data = DashboardData(
        results_dir=path,
        summary=summary,
        episodes=episodes,
        node_sku_kpis=node_sku_kpis,
        trajectories=trajectories,
        has_trajectories=has_trajectories,
    )

    _log.info(
        "Loaded artifacts from %s: %d episodes, %d node-SKU records, trajectories=%s",
        path,
        len(episodes),
        len(node_sku_kpis),
        has_trajectories,
    )
    return data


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
    "get_cached_data",
    "load_artifacts",
    "set_cached_data",
    "validate_artifact_dir",
]
