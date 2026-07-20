"""Experiment configuration and loader.

Top-level experiment config composes all sub-configs by path reference.
load_experiment() resolves each path, loads the YAML, and validates
the full configuration tree before any GPU allocation occurs.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from inventory_lab.graph.types import CompiledGraph

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .compute import (
    DEFAULT_COMPUTE_CONFIG_PATH,
    ComputeConfig,
    find_repo_root,
    resolve_device_sentinel,
)
from .cost import CostConfig
from .demand import DemandConfig
from .evaluation import EvaluationConfig
from .lead_time import LeadTimeConfig
from .policy import SSPolicyConfig
from .simulator import SimulatorConfig
from .tracking import TrackingConfig
from .training import TrainingConfig


class MetadataConfig(BaseModel):
    """Experiment identification and provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    tags: list[str] = []
    owner: str | None = None
    seed: int


class ExecutionConfig(BaseModel):
    """Experiment execution mode flags."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["baseline_only", "train", "evaluate"]
    enable_training: bool = False
    enable_evaluation: bool = True

    @model_validator(mode="after")
    def _mode_matches_flags(self) -> ExecutionConfig:
        if self.mode == "baseline_only" and self.enable_training:
            raise ValueError("mode='baseline_only' conflicts with enable_training=True")
        if self.mode == "train" and not self.enable_training:
            raise ValueError("mode='train' requires enable_training=True")
        if self.mode == "evaluate" and self.enable_training:
            raise ValueError("mode='evaluate' conflicts with enable_training=True")
        return self


class ExperimentConfig(BaseModel):
    """Fully resolved and validated experiment configuration.

    All sub-config fields hold parsed Pydantic objects (not path strings).
    The network field holds a Path to either a compiled graph directory
    (for Phase 1B+) or a network YAML file.

    The ``compute`` field is the single authoritative source for the
    execution device. ``load_experiment`` resolves any
    ``device_source: experiment_compute`` sentinels in simulator
    sub-configs against ``compute.device`` so downstream code
    always reads a literal device string.
    """

    model_config = ConfigDict(extra="forbid")

    metadata: MetadataConfig
    network: Path
    compute: ComputeConfig
    demand: DemandConfig
    lead_time: LeadTimeConfig
    cost: CostConfig
    policy: SSPolicyConfig
    simulator: SimulatorConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    tracking: TrackingConfig | None = None
    execution: ExecutionConfig | None = None
    notes: Any | None = None

    @field_validator("network")
    @classmethod
    def network_path_must_exist(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"Network path does not exist: {v}")
        return v

    @model_validator(mode="after")
    def resolve_and_validate_evaluation_window(self) -> ExperimentConfig:
        """Resolve legacy defaults and require the window to fill the horizon."""
        warmup_steps = self.evaluation.warmup_steps
        if warmup_steps is None:
            warmup_steps = 0

        measurement_steps = self.evaluation.measurement_steps
        if measurement_steps is None:
            measurement_steps = self.simulator.episode_horizon

        if warmup_steps + measurement_steps != self.simulator.episode_horizon:
            raise ValueError(
                "evaluation warmup_steps + measurement_steps must equal simulator "
                f"episode_horizon: {warmup_steps} + {measurement_steps} != "
                f"{self.simulator.episode_horizon}"
            )

        self.evaluation = self.evaluation.model_copy(
            update={
                "warmup_steps": warmup_steps,
                "measurement_steps": measurement_steps,
            }
        )
        return self


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)  # type: ignore[no-any-return]


def _resolve_sub_config(raw_value: str, base_dir: Path) -> dict[str, Any]:
    """Load a YAML sub-config from a path string resolved against base_dir."""
    sub_path = base_dir / raw_value
    if not sub_path.exists():
        raise FileNotFoundError(
            f"Sub-config file not found: {sub_path}\n"
            f"  (resolved from '{raw_value}' relative to '{base_dir}')"
        )
    return _load_yaml(sub_path)


def load_experiment(
    path: Path | str,
    base_dir: Path | str | None = None,
) -> ExperimentConfig:
    """Load, resolve, and validate a full experiment config from a YAML file.

    Sub-config paths in the experiment YAML (e.g. ``demand: configs/demand/normal_iid.yaml``)
    are resolved relative to ``base_dir``. If ``base_dir`` is None, it is auto-detected
    as the repository root (the nearest ancestor directory containing ``pyproject.toml``).

    The ``compute`` field is required and points at a ``ComputeConfig`` YAML
    (default: ``configs/runtime/compute.yaml``). Its ``device`` value is
    substituted into any ``device_source: experiment_compute`` sentinel in the
    simulator sub-configs before validation.

    Args:
        path: Path to the experiment YAML file.
        base_dir: Base directory for resolving sub-config paths. Defaults to
            auto-detected repository root.

    Returns:
        Fully validated ExperimentConfig with all sub-configs parsed.

    Raises:
        FileNotFoundError: If the experiment YAML or any sub-config file is missing.
        pydantic.ValidationError: If any config field fails validation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Experiment config not found: {path}")

    if base_dir is None:
        base_dir = find_repo_root(path)
    base_dir = Path(base_dir)

    raw = _load_yaml(path)

    # Resolve network path (may be a directory or YAML file)
    if "network" not in raw or not raw["network"]:
        raise ValueError(
            f"Experiment config '{path}' is missing a required non-empty 'network' key."
        )
    network_ref = raw["network"]
    network_path = (base_dir / network_ref).resolve()

    # Resolve compute config (single authoritative source for device).
    compute_ref = raw.get("compute") or DEFAULT_COMPUTE_CONFIG_PATH
    compute = ComputeConfig(**_resolve_sub_config(compute_ref, base_dir))

    raw_simulator = resolve_device_sentinel(
        _resolve_sub_config(raw["simulator"], base_dir),
        compute,
        context=f"Simulator config under experiment '{path}'",
    )

    demand = DemandConfig(**_resolve_sub_config(raw["demand"], base_dir))
    lead_time = LeadTimeConfig(**_resolve_sub_config(raw["lead_time"], base_dir))
    cost = CostConfig(**_resolve_sub_config(raw["cost"], base_dir))
    policy = SSPolicyConfig(**_resolve_sub_config(raw["policy"], base_dir))
    simulator = SimulatorConfig(**raw_simulator)
    training = TrainingConfig(**_resolve_sub_config(raw["training"], base_dir))
    evaluation = EvaluationConfig(**_resolve_sub_config(raw["evaluation"], base_dir))

    resolved: dict[str, Any] = {
        "metadata": raw["metadata"],
        "network": network_path,
        "compute": compute,
        "demand": demand,
        "lead_time": lead_time,
        "cost": cost,
        "policy": policy,
        "simulator": simulator,
        "training": training,
        "evaluation": evaluation,
    }

    if "tracking" in raw:
        tracking_raw = raw["tracking"]
        if isinstance(tracking_raw, str):
            tracking_raw = _resolve_sub_config(tracking_raw, base_dir)
        resolved["tracking"] = TrackingConfig(**tracking_raw)
    if "execution" in raw:
        resolved["execution"] = raw["execution"]
    if "notes" in raw:
        resolved["notes"] = raw["notes"]

    return ExperimentConfig(**resolved)


def validate_experiment_consistency(
    config: ExperimentConfig,
    graph: CompiledGraph,
) -> list[str]:
    """Cross-check sub-configs against the compiled graph.

    Returns a list of error messages.  An empty list means all checks passed.
    Call this after ``load_experiment()`` and ``compile_graph()`` to fail fast
    before any GPU allocation.

    Parameters
    ----------
    config:
        Fully loaded experiment config.
    graph:
        Compiled graph (``CompiledGraph``) with node/edge mappings.
    """
    errors: list[str] = []
    node_names = set(graph.node_idx_to_name.values())

    # Retailer names from graph
    retailer_names = {
        graph.node_idx_to_name[i] for i in range(graph.num_nodes) if graph.retailer_mask[i]
    }

    serviceable_skus_by_node = graph.serviceable_skus_by_node()

    # Demand target_nodes must be retailer nodes
    sku_ids = set(graph.sku_id_to_idx.keys())
    for name in config.demand.target_nodes:
        if name not in retailer_names:
            errors.append(
                f"Demand target_node '{name}' not in graph retailer nodes: {sorted(retailer_names)}"
            )
            continue
        demand_params = config.demand.target_nodes[name]
        if demand_params.per_sku is not None:
            serviceable = serviceable_skus_by_node.get(name, set())
            for sku_id in demand_params.per_sku:
                if int(sku_id) not in sku_ids:
                    errors.append(
                        f"Demand target_node '{name}' has unknown sku_id "
                        f"'{sku_id}' not in graph sku_ids: {sorted(sku_ids)}"
                    )
            unsupported = sorted(
                int(sku_id)
                for sku_id in demand_params.per_sku
                if int(sku_id) in sku_ids and int(sku_id) not in serviceable
            )
            if unsupported:
                errors.append(
                    f"Demand target_node '{name}' includes sku_ids with no inbound "
                    f"supply path: {unsupported}. "
                    f"Serviceable sku_ids for this node: {sorted(serviceable)}"
                )
        else:
            serviceable = serviceable_skus_by_node.get(name, set())
            if serviceable and serviceable != sku_ids:
                errors.append(
                    f"Demand target_node '{name}' uses scalar mean/std for all "
                    f"SKUs, but only a subset is serviceable via inbound edges: "
                    f"{sorted(serviceable)}. Use per_sku for this node."
                )

    # Policy parameter nodes must be known nodes with serviceable SKUs
    for name in config.policy.parameters:
        if name not in node_names:
            errors.append(
                f"Policy parameter node '{name}' not in graph nodes: {sorted(node_names)}"
            )
            continue
        serviceable = serviceable_skus_by_node.get(name, set())
        params = config.policy.parameters[name]
        if params.per_sku is not None:
            for sku_id in params.per_sku:
                sid = int(sku_id)
                if sid not in sku_ids:
                    errors.append(
                        f"Policy parameter node '{name}' has unknown sku_id "
                        f"'{sku_id}' not in graph sku_ids: {sorted(sku_ids)}"
                    )
                elif sid not in serviceable:
                    errors.append(
                        f"Policy parameter node '{name}' includes sku_id "
                        f"{sid} with no inbound supply path. "
                        f"Serviceable sku_ids: {sorted(serviceable)}"
                    )
        else:
            if serviceable and serviceable != sku_ids:
                errors.append(
                    f"Policy parameter node '{name}' uses scalar s/S for all "
                    f"SKUs, but only a subset is serviceable via inbound edges: "
                    f"{sorted(serviceable)}. Use per_sku for this node."
                )

    # Initial inventory: reject ineligible SKU entries
    supplier_names = {
        graph.node_idx_to_name[i] for i in range(graph.num_nodes) if graph.supplier_mask[i]
    }
    inv_cfg = config.simulator.initial_inventory
    if inv_cfg is not None:
        extra = inv_cfg.model_extra or {}
        for node_name, value in extra.items():
            if node_name not in node_names:
                errors.append(
                    f"Initial inventory node '{node_name}' not in graph nodes: {sorted(node_names)}"
                )
                continue
            if node_name in supplier_names:
                continue
            serviceable = serviceable_skus_by_node.get(node_name, set())
            if isinstance(value, dict):
                for sku_id in value:
                    sid = int(sku_id)
                    if sid not in sku_ids:
                        errors.append(
                            f"Initial inventory node '{node_name}' has unknown "
                            f"sku_id {sid} not in graph sku_ids: {sorted(sku_ids)}"
                        )
                    elif sid not in serviceable:
                        errors.append(
                            f"Initial inventory node '{node_name}' includes "
                            f"sku_id {sid} with no inbound supply path. "
                            f"Serviceable sku_ids: {sorted(serviceable)}"
                        )
            else:
                if serviceable and serviceable != sku_ids:
                    errors.append(
                        f"Initial inventory node '{node_name}' uses scalar value "
                        f"broadcast to all SKUs, but only a subset is serviceable "
                        f"via inbound edges: {sorted(serviceable)}. "
                        f"Use per_sku initial inventory for this node."
                    )

    # Cost holding_cost / lost_sales_penalty / fixed_order_cost node names
    for name in config.cost.holding_cost:
        if name not in node_names:
            errors.append(
                f"Cost holding_cost node '{name}' not in graph nodes: {sorted(node_names)}"
            )

    for name in config.cost.lost_sales_penalty:
        if name not in node_names:
            errors.append(
                f"Cost lost_sales_penalty node '{name}' not in graph nodes: {sorted(node_names)}"
            )

    for name in config.cost.fixed_order_cost:
        if name not in node_names:
            errors.append(
                f"Cost fixed_order_cost node '{name}' not in graph nodes: {sorted(node_names)}"
            )

    # Lead-time edge_overrides keys must be valid edge IDs
    edge_ids = set(graph.edge_id_to_idx.keys())
    for eid in config.lead_time.edge_overrides:
        if eid not in edge_ids:
            errors.append(f"Lead-time edge_override '{eid}' not in graph edges: {sorted(edge_ids)}")

    # Lead-time edge_groups keys should match graph lane_type values
    from inventory_lab.graph.types import LANE_TYPE_MAP

    valid_lane_types = set(LANE_TYPE_MAP.keys())
    for group_name in config.lead_time.edge_groups:
        upper = group_name.strip().upper()
        if upper not in valid_lane_types:
            errors.append(
                f"Lead-time edge_group '{group_name}' not a known lane_type: "
                f"{sorted(valid_lane_types)}"
            )

    # Verify every lane type present in the graph has a corresponding edge_group
    # in the lead-time config.  A missing group causes a KeyError at runtime
    # in LeadTimeModule construction.
    _lane_int_to_str: dict[int, str] = {v: k for k, v in LANE_TYPE_MAP.items()}
    graph_lane_types = {
        _lane_int_to_str[int(lt)]
        for lt in graph.lane_types.unique().tolist()  # type: ignore[no-untyped-call]
    }
    configured_groups = {g.strip().upper() for g in config.lead_time.edge_groups}
    missing_groups = graph_lane_types - configured_groups
    for group in sorted(missing_groups):
        errors.append(
            f"Graph has edges with lane_type '{group}' but lead-time config "
            f"has no edge_group for it.  Add an '{group}' entry to "
            f"lead_time.edge_groups to avoid a runtime KeyError."
        )

    return errors


__all__ = [
    "ExecutionConfig",
    "ExperimentConfig",
    "MetadataConfig",
    "load_experiment",
    "validate_experiment_consistency",
]
