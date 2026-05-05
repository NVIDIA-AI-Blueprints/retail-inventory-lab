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
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

_log = logging.getLogger(__name__)

_REQUIRED_FILES = ("summary.json", "episodes.parquet", "node_sku_kpis.parquet")
_OPTIONAL_CONTEXT_FILES = (
    "manifest.json",
    "resolved_config.json",
    "score.json",
    "candidate_record.json",
    "candidate_summary.json",
    "baseline_summary.json",
    "ts1_readiness.json",
    "champion_review.json",
    "validation_commands.json",
)


class ArtifactValidationError(Exception):
    """Raised when the artifact directory is missing required files."""


@dataclass
class DashboardContext:
    """Optional evaluator provenance adjacent to dashboard-ready artifacts."""

    manifest: dict[str, Any] = field(default_factory=dict)
    resolved_config: dict[str, Any] = field(default_factory=dict)
    score: dict[str, Any] = field(default_factory=dict)
    candidate_record: dict[str, Any] = field(default_factory=dict)
    candidate_summary: dict[str, Any] = field(default_factory=dict)
    baseline_summary: dict[str, Any] = field(default_factory=dict)
    ts1_readiness: dict[str, Any] = field(default_factory=dict)
    champion_review: dict[str, Any] = field(default_factory=dict)
    validation_commands_artifact: dict[str, Any] = field(default_factory=dict)
    available_files: dict[str, str] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    source_dir: Path | None = None

    @property
    def has_context(self) -> bool:
        """Return True when any optional provenance artifact was loaded."""
        return any(
            (
                self.manifest,
                self.resolved_config,
                self.score,
                self.candidate_record,
                self.candidate_summary,
                self.baseline_summary,
                self.ts1_readiness,
                self.champion_review,
                self.validation_commands_artifact,
            )
        )

    @property
    def candidate_id(self) -> str | None:
        """Resolve the candidate ID from score or candidate record artifacts."""
        candidate_id = self.score.get("candidate_id") or self.candidate_record.get("candidate_id")
        return str(candidate_id) if candidate_id is not None else None

    @property
    def candidate_label(self) -> str:
        """Human-readable candidate or baseline label for dashboard context."""
        candidate_id = self.candidate_id
        if candidate_id:
            return candidate_id
        return "baseline or standalone evaluation"

    @property
    def mean_total_cost(self) -> float | None:
        """Return evaluator-owned mean_total_cost when present in score.json."""
        metrics = self.score.get("metrics")
        if not isinstance(metrics, Mapping):
            return None
        value = metrics.get("mean_total_cost")
        if isinstance(value, int | float):
            return float(value)
        return None

    @property
    def baseline_comparisons(self) -> list[dict[str, Any]]:
        """Return candidate-vs-baseline comparisons from score.json."""
        raw = self.score.get("baseline_comparisons", [])
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw if isinstance(item, Mapping)]

    @property
    def validation_commands(self) -> list[str]:
        """Return validation commands from loaded review/context artifacts."""
        commands: list[str] = []
        for payload in (
            self.validation_commands_artifact,
            self.champion_review,
            self.score,
            self.candidate_record,
            self.manifest,
            self.resolved_config,
        ):
            commands.extend(_commands_from_mapping(payload))
        return list(dict.fromkeys(commands))

    @property
    def referenced_artifacts(self) -> dict[str, str]:
        """Return loaded and referenced artifact paths for provenance display."""
        artifacts = dict(self.available_files)
        for payload in (self.score, self.candidate_record, self.champion_review):
            artifacts.update(_string_map(payload.get("artifacts")))
            artifacts.update(_string_map(payload.get("artifact_paths")))
            artifacts.update(_string_map(payload.get("source_artifacts")))
        return dict(sorted(artifacts.items()))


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
    context: DashboardContext = field(default_factory=DashboardContext)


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
        raise ArtifactValidationError(f"Missing required artifacts in {path}: {', '.join(missing)}")
    return path


def load_artifacts(
    results_dir: str | Path,
    *,
    context_dir: str | Path | None = None,
) -> DashboardData:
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
            trajectories[key] = torch.load(pt_file, weights_only=True, map_location="cpu")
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
    context = _load_dashboard_context(path, context_dir=context_dir)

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
        context=context,
    )

    _log.info(
        "Loaded artifacts from %s: %d episodes, %d node-SKU records, trajectories=%s",
        path,
        len(episodes),
        len(node_sku_kpis),
        has_trajectories,
    )
    return data


def _load_dashboard_context(
    results_dir: Path,
    *,
    context_dir: str | Path | None = None,
) -> DashboardContext:
    """Load optional provenance JSON without changing required KPI semantics."""
    context_root = Path(context_dir) if context_dir is not None else results_dir
    context = DashboardContext(source_dir=context_root)
    for name in _OPTIONAL_CONTEXT_FILES:
        artifact_path = context_root / name
        if not artifact_path.exists():
            if context_root == results_dir:
                continue
            fallback_path = results_dir / name
            if not fallback_path.exists():
                continue
            artifact_path = fallback_path
        if not artifact_path.is_file():
            continue
        payload, issue = _read_optional_json_object(artifact_path, name)
        context.available_files[name] = str(artifact_path)
        if issue is not None:
            context.issues.append(issue)
            continue
        if name == "manifest.json":
            context.manifest = payload
        elif name == "resolved_config.json":
            context.resolved_config = payload
        elif name == "score.json":
            context.score = payload
        elif name == "candidate_record.json":
            context.candidate_record = payload
        elif name == "candidate_summary.json":
            context.candidate_summary = payload
        elif name == "baseline_summary.json":
            context.baseline_summary = payload
        elif name == "ts1_readiness.json":
            context.ts1_readiness = payload
        elif name == "champion_review.json":
            context.champion_review = payload
        elif name == "validation_commands.json":
            context.validation_commands_artifact = payload
    return context


def _read_optional_json_object(path: Path, name: str) -> tuple[dict[str, Any], str | None]:
    """Read an optional JSON object and return a non-fatal issue on failure."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"Could not parse {name}: {exc}"
    if not isinstance(payload, Mapping):
        return {}, f"{name} must contain a JSON object for dashboard context."
    return dict(payload), None


def _commands_from_mapping(payload: dict[str, Any]) -> list[str]:
    raw = payload.get("validation_commands")
    commands: list[str] = []
    if isinstance(raw, list):
        commands.extend(str(item) for item in raw if isinstance(item, str) and item)
    elif isinstance(raw, str) and raw:
        commands.append(raw)
    extra = payload.get("extra")
    if isinstance(extra, Mapping):
        commands.extend(_commands_from_mapping(dict(extra)))
    return commands


def _string_map(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {str(k): str(v) for k, v in value.items() if isinstance(v, str)}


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
            node_sku_kpis[["node_idx", "node"]].drop_duplicates().sort_values(by="node_idx")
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
    "DashboardContext",
    "DashboardData",
    "format_node_display_name",
    "get_cached_data",
    "load_artifacts",
    "set_cached_data",
    "validate_artifact_dir",
]
