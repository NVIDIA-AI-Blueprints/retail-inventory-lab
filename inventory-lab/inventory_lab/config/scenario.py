# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic, digest-bound simulator scenario bundles."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Any, cast

import torch
import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.config.simulator import (
    InitialStateConfig,
    SupplierModelConfig,
)
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.graph.types import LANE_TYPE_MAP, CompiledGraph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.state import build_scenario_initial_inventory_template

DEFAULT_SCENARIO_ID = "constrained_economic_sku_classes"

SAFE_SCENARIO_ID = re.compile(r"^[a-z][a-z0-9_-]*$")
GRAPH_INPUT_FILENAMES = frozenset(
    {
        "compiled_graphs.csv",
        "compiled_nodes.csv",
        "compiled_edges.csv",
        "compiled_edge_skus.csv",
        "compiled_capacity_constraints.csv",
        "compiled_capacity_constraint_members.csv",
    }
)
SCENARIO_COMPONENTS_DIGEST_SCHEMA_VERSION = 1
SCENARIO_COMPONENTS_DIGEST_ALGORITHM = "sha256"


def _validate_relative_path(value: str, *, field_name: str) -> str:
    if not value or "\\" in value:
        raise ValueError(f"{field_name} must be a non-empty POSIX-relative path")
    path = PurePosixPath(value)
    if (
        path == PurePosixPath(".")
        or path.is_absolute()
        or any(part == ".." for part in path.parts)
        or path.as_posix() != value
    ):
        raise ValueError(f"{field_name} must be a safe POSIX-relative path")
    return value


class ScenarioReference(BaseModel):
    """Reference to either a built-in ID or a workspace-relative bundle path."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    path: str | None = None

    @field_validator("id")
    @classmethod
    def id_must_be_a_safe_slug(cls, value: str | None) -> str | None:
        if value is not None and not SAFE_SCENARIO_ID.fullmatch(value):
            raise ValueError("id must be a safe slug matching ^[a-z][a-z0-9_-]*$")
        return value

    @field_validator("path")
    @classmethod
    def path_must_be_safe(cls, value: str | None) -> str | None:
        return value if value is None else _validate_relative_path(value, field_name="path")

    @model_validator(mode="after")
    def exactly_one_source(self) -> ScenarioReference:
        if (self.id is None) == (self.path is None):
            raise ValueError("exactly one of id or path must be provided")
        return self


class ScenarioConfig(BaseModel):
    """Strict schema-version-1 manifest for one atomic simulator scenario."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    compiled_graph: str
    demand: str
    lead_time: str
    objective: str
    initial_state: str
    supplier: str

    @field_validator("schema_version")
    @classmethod
    def schema_version_must_be_one(cls, value: int) -> int:
        if value != 1:
            raise ValueError(f"unsupported scenario schema_version {value}; expected 1")
        return value

    @field_validator(
        "compiled_graph", "demand", "lead_time", "objective", "initial_state", "supplier"
    )
    @classmethod
    def child_paths_must_be_safe(cls, value: str, info: Any) -> str:
        return _validate_relative_path(value, field_name=info.field_name)

    @model_validator(mode="after")
    def child_references_must_be_unique(self) -> ScenarioConfig:
        refs = (
            self.compiled_graph,
            self.demand,
            self.lead_time,
            self.objective,
            self.initial_state,
            self.supplier,
        )
        if len(set(refs)) != len(refs):
            raise ValueError("scenario child references must be unique")
        return self


class ScenarioCatalog(BaseModel):
    """Strict versioned built-in scenario catalog."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    scenarios: dict[str, str]

    @field_validator("schema_version")
    @classmethod
    def schema_version_must_be_one(cls, value: int) -> int:
        if value != 1:
            raise ValueError(f"unsupported catalog schema_version {value}; expected 1")
        return value

    @field_validator("scenarios")
    @classmethod
    def entries_must_be_safe_and_unique(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("scenario catalog cannot be empty")
        paths: list[str] = []
        for scenario_id, path in value.items():
            if not SAFE_SCENARIO_ID.fullmatch(scenario_id):
                raise ValueError(f"catalog scenario ID '{scenario_id}' is not a safe slug")
            paths.append(_validate_relative_path(path, field_name=f"scenarios.{scenario_id}"))
        if len(set(paths)) != len(paths):
            raise ValueError("catalog bundle paths must be unique")
        return value


@dataclass(frozen=True)
class LoadedScenario:
    """Validated scenario manifest and resolved semantic child models."""

    reference: ScenarioReference
    bundle_root: Path
    digest: str
    config: ScenarioConfig
    demand: ActualDemandConfig
    lead_time: ActualLeadTimeConfig
    objective: ObjectiveConfig
    initial_state: InitialStateConfig
    supplier: SupplierModelConfig


@dataclass(frozen=True)
class ScenarioComponents:
    """Resolved scenario-owned simulator components on one selected device."""

    scenario: LoadedScenario
    graph: CompiledGraph
    cost_module: CostModule
    demand_sampler: DemandSampler
    lead_time_module: LeadTimeModule
    initial_inventory_template: torch.Tensor
    device: str


def _canonical_json_payload(value: Any, *, map_value: bool = False) -> bytes:
    if map_value:
        value = [[key, item] for key, item in sorted(value.items())]
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _canonical_tensor_payload(value: torch.Tensor) -> bytes:
    dtype_names = {
        torch.bool: "bool",
        torch.float32: "float32",
        torch.int64: "int64",
    }
    try:
        dtype_name = dtype_names[value.dtype]
    except KeyError as exc:
        raise TypeError(f"unsupported execution-identity tensor dtype: {value.dtype}") from exc
    dtype_bytes = dtype_name.encode("utf-8")
    cpu_value = value.detach().to(device="cpu").contiguous()
    raw = cpu_value.numpy().tobytes(order="C")
    parts = [
        len(dtype_bytes).to_bytes(8, byteorder="big", signed=False),
        dtype_bytes,
        value.ndim.to_bytes(8, byteorder="big", signed=False),
    ]
    parts.extend(
        dimension.to_bytes(8, byteorder="big", signed=True)
        for dimension in value.shape
    )
    parts.extend(
        [
            len(raw).to_bytes(8, byteorder="big", signed=False),
            raw,
        ]
    )
    return b"".join(parts)


def _update_digest_field(digest: Any, name: str, payload: bytes) -> None:
    name_bytes = name.encode("utf-8")
    digest.update(len(name_bytes).to_bytes(8, byteorder="big", signed=False))
    digest.update(name_bytes)
    digest.update(len(payload).to_bytes(8, byteorder="big", signed=False))
    digest.update(payload)


def scenario_components_digest(components: ScenarioComponents) -> str:
    """Return the canonical device-independent identity of resolved execution truth."""
    digest = hashlib.sha256()

    def scalar(name: str, value: Any) -> None:
        _update_digest_field(digest, name, _canonical_json_payload(value))

    def mapping(name: str, value: dict[Any, Any]) -> None:
        _update_digest_field(
            digest,
            name,
            _canonical_json_payload(value, map_value=True),
        )

    def tensor(name: str, value: torch.Tensor) -> None:
        _update_digest_field(digest, name, _canonical_tensor_payload(value))

    graph = components.graph
    capacity = graph.capacity_pools
    actual_costs = components.cost_module.actual_parameters
    demand = components.scenario.demand
    lead_time = components.scenario.lead_time
    lead_time_module = components.lead_time_module

    scalar("schema_version", SCENARIO_COMPONENTS_DIGEST_SCHEMA_VERSION)
    scalar("source_scenario_digest", components.scenario.digest)

    scalar("graph.compiled_graph_id", graph.compiled_graph_id)
    scalar("graph.graph_name", graph.graph_name)
    scalar("graph.num_nodes", graph.num_nodes)
    scalar("graph.num_edges", graph.num_edges)
    scalar("graph.num_skus", graph.num_skus)
    scalar("graph.num_actions", graph.num_actions)
    mapping("graph.node_id_to_idx", graph.node_id_to_idx)
    mapping("graph.edge_id_to_idx", graph.edge_id_to_idx)
    mapping("graph.sku_id_to_idx", graph.sku_id_to_idx)
    mapping("graph.node_idx_to_name", graph.node_idx_to_name)
    mapping("graph.node_name_to_idx", graph.node_name_to_idx)
    scalar("graph.has_finite_supplier_cap", graph.has_finite_supplier_cap)
    scalar("graph.capacity_pools.cycle_length", capacity.cycle_length)

    tensor("graph.node_types", graph.node_types)
    tensor("graph.retailer_mask", graph.retailer_mask)
    tensor("graph.supplier_mask", graph.supplier_mask)
    tensor("graph.edge_src", graph.edge_src)
    tensor("graph.edge_dst", graph.edge_dst)
    tensor("graph.lane_types", graph.lane_types)
    tensor("graph.edge_priority", graph.edge_priority)
    tensor("graph.edge_sku_mask", graph.edge_sku_mask)
    tensor("graph.edge_sku_mask_f32", graph.edge_sku_mask_f32)
    tensor("graph.action_edge", graph.action_edge)
    tensor("graph.action_sku", graph.action_sku)
    tensor("graph.inbound_edges", graph.inbound_edges)
    tensor("graph.outbound_edges", graph.outbound_edges)
    tensor("graph.edge_costs", graph.edge_costs)
    tensor("graph.edge_fixed_costs", graph.edge_fixed_costs)
    tensor("graph.edge_ship_bounds", graph.edge_ship_bounds)
    tensor("graph.capacity_pools.edge_pool_idx", capacity.edge_pool_idx)
    tensor("graph.capacity_pools.pool_daily_cap", capacity.pool_daily_cap)
    tensor(
        "graph.capacity_pools.pool_bucket_daily_caps",
        capacity.pool_bucket_daily_caps,
    )
    tensor(
        "graph.capacity_pools.bucket_day_boundaries",
        capacity.bucket_day_boundaries,
    )
    tensor("graph.capacity_pools.pool_edge_coeff", capacity.pool_edge_coeff)
    tensor("graph.supplier_out_cap", graph.supplier_out_cap)
    tensor("graph.retailer_indices", graph.retailer_indices)

    tensor("cost.actual.holding", actual_costs.holding)
    tensor("cost.actual.lost_sales_penalty", actual_costs.lost_sales_penalty)
    tensor("cost.actual.fixed_order", actual_costs.fixed_order)
    tensor("cost.actual.variable_order", actual_costs.variable_order)
    tensor("cost.actual.shipping", actual_costs.shipping)

    scalar("demand.family", demand.family)
    scalar("demand.nonnegative_projection", demand.nonnegative_projection)
    scalar("demand.integer_projection", demand.integer_projection)
    tensor("demand.mu", components.demand_sampler.mu)
    tensor("demand.sigma", components.demand_sampler.sigma)
    if demand.family == "negative_binomial":
        sampler = components.demand_sampler
        assert sampler._gamma_shape is not None and sampler._gamma_scale is not None
        tensor("demand.gamma_shape", sampler._gamma_shape)
        tensor("demand.gamma_scale", sampler._gamma_scale)

    scalar("lead_time.mode", lead_time.mode)
    scalar("lead_time.family", lead_time.family)
    scalar("lead_time.sampling_scope", lead_time.sampling_scope)
    scalar("lead_time.bucket_semantics", lead_time.bucket_semantics)
    scalar("lead_time.integer_projection", lead_time.integer_projection)
    scalar("lead_time.clamp_min", lead_time_module.clamp_min)
    scalar("lead_time.clamp_max", lead_time_module.clamp_max)
    scalar("lead_time.L_max", lead_time_module.L_max)
    tensor("lead_time.mu_e", lead_time_module.mu_e)
    tensor("lead_time.sigma_e", lead_time_module.sigma_e)
    tensor("lead_time.mu_ek", lead_time_module.mu_ek)
    tensor("lead_time.sigma_ek", lead_time_module.sigma_ek)
    tensor("lead_time.lead_times_ek", lead_time_module.lead_times_ek)
    if lead_time.family == "categorical":
        assert lead_time_module._categorical_days is not None
        assert lead_time_module._categorical_probabilities is not None
        assert lead_time_module._categorical_cdf is not None
        tensor("lead_time.categorical_days", lead_time_module._categorical_days)
        tensor("lead_time.categorical_probabilities", lead_time_module._categorical_probabilities)
        tensor("lead_time.categorical_cdf", lead_time_module._categorical_cdf)

    tensor("initial_inventory_template", components.initial_inventory_template)
    return digest.hexdigest()


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    if not isinstance(raw, dict):
        raise ValueError(f"YAML document must be a mapping: {path}")
    return cast(dict[str, Any], raw)


def _ensure_contained(root: Path, target: Path, *, description: str) -> Path:
    current = target
    while current != root.parent:
        if current.is_symlink():
            raise ValueError(f"symlinks are not allowed in scenario bundles: {current}")
        if current == root:
            break
        current = current.parent
    root_resolved = root.resolve()
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{description} resolves outside scenario bundle: {target}") from exc
    return target_resolved


def _declared_input_paths(bundle_root: Path, config: ScenarioConfig) -> list[Path]:
    root = bundle_root.resolve()
    scenario_path = _ensure_contained(root, root / "scenario.yaml", description="scenario.yaml")
    if not scenario_path.is_file():
        raise FileNotFoundError(f"Scenario manifest not found: {scenario_path}")
    paths = [scenario_path]
    for field_name in ("demand", "lead_time", "objective", "initial_state", "supplier"):
        relative = getattr(config, field_name)
        child = _ensure_contained(root, root / relative, description=field_name)
        if not child.is_file():
            raise FileNotFoundError(f"Scenario {field_name} input not found: {child}")
        paths.append(child)

    graph_dir = _ensure_contained(
        root, root / config.compiled_graph, description="compiled_graph"
    )
    if not graph_dir.is_dir():
        raise FileNotFoundError(f"Compiled graph directory not found: {graph_dir}")
    csv_names = {path.name for path in graph_dir.iterdir() if path.suffix.lower() == ".csv"}
    missing = sorted(GRAPH_INPUT_FILENAMES - csv_names)
    unrecognized = sorted(csv_names - GRAPH_INPUT_FILENAMES)
    if missing or unrecognized:
        details = []
        if missing:
            details.append(f"missing CSV inputs: {missing}")
        if unrecognized:
            details.append(f"unrecognized CSV inputs: {unrecognized}")
        raise ValueError("invalid compiled graph input set; " + "; ".join(details))
    for filename in GRAPH_INPUT_FILENAMES:
        graph_file = _ensure_contained(root, graph_dir / filename, description=filename)
        if not graph_file.is_file():
            raise FileNotFoundError(f"Compiled graph input not found: {graph_file}")
        paths.append(graph_file)
    relative_paths = [path.relative_to(root).as_posix() for path in paths]
    if len(set(relative_paths)) != len(relative_paths):
        raise ValueError("scenario contains duplicate declared inputs")
    return paths


def scenario_bundle_digest(bundle_root: str | Path) -> str:
    """Return the specified framed SHA-256 identity for a scenario bundle."""
    root = Path(bundle_root)
    if root.is_symlink():
        raise ValueError(f"scenario bundle root cannot be a symlink: {root}")
    manifest = ScenarioConfig.model_validate(_load_yaml_mapping(root / "scenario.yaml"))
    paths = _declared_input_paths(root, manifest)
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root.resolve()).as_posix()):
        relative = path.relative_to(root.resolve()).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _package_scenario_root() -> Path:
    resource = resources.files("inventory_lab").joinpath("scenarios")
    return Path(os.fspath(cast(Any, resource)))


def _load_catalog(root: Path) -> ScenarioCatalog:
    catalog_path = _ensure_contained(root, root / "catalog.yaml", description="catalog")
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Scenario catalog not found: {catalog_path}")
    return ScenarioCatalog.model_validate(_load_yaml_mapping(catalog_path))


def resolve_scenario_bundle(
    reference: ScenarioReference,
    *,
    workspace_root: str | Path | None = None,
    catalog_root: str | Path | None = None,
) -> Path:
    """Resolve a validated reference without constructing simulator components."""
    if reference.id is not None:
        root = Path(catalog_root) if catalog_root is not None else _package_scenario_root()
        catalog = _load_catalog(root)
        if reference.id not in catalog.scenarios:
            available = ", ".join(sorted(catalog.scenarios))
            raise ValueError(
                f"Unknown built-in scenario ID '{reference.id}'. Available IDs: {available}"
            )
        bundle = _ensure_contained(
            root, root / catalog.scenarios[reference.id], description="catalog bundle"
        )
    else:
        if workspace_root is None:
            raise ValueError("workspace_root is required for a path-based scenario reference")
        root = Path(workspace_root)
        assert reference.path is not None
        bundle = _ensure_contained(root, root / reference.path, description="workspace scenario")
    if not bundle.is_dir():
        raise FileNotFoundError(f"Scenario bundle directory not found: {bundle}")
    return bundle


def load_scenario(
    reference: ScenarioReference | str,
    *,
    workspace_root: str | Path | None = None,
    catalog_root: str | Path | None = None,
) -> LoadedScenario:
    """Load and validate one built-in or workspace-local scenario bundle."""
    resolved_reference = (
        ScenarioReference(id=reference) if isinstance(reference, str) else reference
    )
    bundle_root = resolve_scenario_bundle(
        resolved_reference, workspace_root=workspace_root, catalog_root=catalog_root
    )
    digest = scenario_bundle_digest(bundle_root)
    manifest = ScenarioConfig.model_validate(
        _load_yaml_mapping(bundle_root / "scenario.yaml")
    )
    _declared_input_paths(bundle_root, manifest)
    return LoadedScenario(
        reference=resolved_reference,
        bundle_root=bundle_root,
        digest=digest,
        config=manifest,
        demand=ActualDemandConfig.model_validate(
            _load_yaml_mapping(bundle_root / manifest.demand)
        ),
        lead_time=ActualLeadTimeConfig.model_validate(
            _load_yaml_mapping(bundle_root / manifest.lead_time)
        ),
        objective=ObjectiveConfig.model_validate(
            _load_yaml_mapping(bundle_root / manifest.objective)
        ),
        initial_state=InitialStateConfig.model_validate(
            _load_yaml_mapping(bundle_root / manifest.initial_state)
        ),
        supplier=SupplierModelConfig.model_validate(
            _load_yaml_mapping(bundle_root / manifest.supplier)
        ),
    )


def validate_scenario_consistency(scenario: LoadedScenario, graph: CompiledGraph) -> list[str]:
    """Cross-check all scenario semantics against the compiled graph."""
    errors: list[str] = []
    node_names = set(graph.node_idx_to_name.values())
    retailer_names = {
        graph.node_idx_to_name[index]
        for index in range(graph.num_nodes)
        if bool(graph.retailer_mask[index])
    }
    supplier_names = {
        graph.node_idx_to_name[index]
        for index in range(graph.num_nodes)
        if bool(graph.supplier_mask[index])
    }
    sku_ids = set(graph.sku_id_to_idx)
    serviceable = graph.serviceable_skus_by_node()

    for name, params in scenario.demand.target_nodes.items():
        if name not in retailer_names:
            errors.append(f"Demand target_node '{name}' not in graph retailer nodes")
            continue
        eligible = serviceable.get(name, set())
        if params.per_sku is not None:
            for sku_id in params.per_sku:
                if sku_id not in sku_ids:
                    errors.append(f"Demand target_node '{name}' has unknown sku_id '{sku_id}'")
                elif sku_id not in eligible:
                    errors.append(
                        f"Demand target_node '{name}' includes sku_id {sku_id} "
                        "with no inbound supply path"
                    )
        elif eligible != sku_ids:
            errors.append(
                f"Demand target_node '{name}' uses scalar values without inbound eligibility "
                "for every compiled SKU (partial or empty assortment)"
            )

    for name, value in scenario.initial_state.inventory.items():
        if name not in node_names:
            errors.append(f"Initial inventory node '{name}' not in graph nodes")
            continue
        if name in supplier_names:
            continue
        if isinstance(value, dict):
            eligible = serviceable.get(name, set())
            for sku_id in value:
                if sku_id not in sku_ids:
                    errors.append(f"Initial inventory node '{name}' has unknown sku_id {sku_id}")
                elif sku_id not in eligible:
                    errors.append(
                        f"Initial inventory node '{name}' includes sku_id {sku_id} "
                        "with no inbound supply path"
                    )
        elif serviceable.get(name, set()) not in (set(), sku_ids):
            errors.append(
                f"Initial inventory node '{name}' uses a scalar for a partial assortment"
            )

    for field_name in ("holding_cost", "lost_sales_penalty", "fixed_order_cost"):
        for name in getattr(scenario.objective, field_name):
            if name not in node_names:
                errors.append(f"Objective {field_name} node '{name}' not in graph nodes")

    for field_name in ("holding_cost", "lost_sales_penalty"):
        for name, rates in getattr(scenario.objective, field_name).items():
            unknown = set(rates.per_sku) - sku_ids
            if unknown:
                errors.append(f"Objective {field_name} node '{name}' has unknown SKU IDs {sorted(unknown)}")

    edge_ids = set(graph.edge_id_to_idx)
    for edge_id in scenario.lead_time.edge_overrides:
        if edge_id not in edge_ids:
            errors.append(f"Lead-time edge_override '{edge_id}' not in graph edges")
    configured_groups = {name.strip().upper() for name in scenario.lead_time.edge_groups}
    unknown_groups = configured_groups - set(LANE_TYPE_MAP)
    for group in sorted(unknown_groups):
        errors.append(f"Lead-time edge_group '{group}' is not a known lane_type")
    inverse_lane_types = {value: key for key, value in LANE_TYPE_MAP.items()}
    graph_groups = {
        inverse_lane_types[int(value)]
        for value in graph.lane_types.unique().tolist()  # type: ignore[no-untyped-call]
    }
    for group in sorted(graph_groups - configured_groups):
        errors.append(f"Graph lane_type '{group}' has no lead-time edge_group")
    return errors


def load_scenario_components(
    reference: ScenarioReference | str,
    *,
    device: str = "cpu",
    workspace_root: str | Path | None = None,
    catalog_root: str | Path | None = None,
) -> ScenarioComponents:
    """Load one scenario and assemble its simulator-owned components."""
    scenario = load_scenario(
        reference, workspace_root=workspace_root, catalog_root=catalog_root
    )
    graph = compile_graph(scenario.bundle_root / scenario.config.compiled_graph, device=device)
    device = str(graph.device)
    errors = validate_scenario_consistency(scenario, graph)
    if errors:
        details = "\n".join(f"- {message}" for message in errors)
        raise ValueError(f"Scenario is inconsistent with compiled graph:\n{details}")

    if scenario.supplier.mode == "capacitated":
        assert scenario.supplier.capacity_per_period is not None
        graph.supplier_out_cap = torch.where(
            graph.supplier_mask,
            torch.tensor(
                scenario.supplier.capacity_per_period, dtype=torch.float32, device=graph.device
            ),
            graph.supplier_out_cap,
        )
        graph.has_finite_supplier_cap = True

    components = ScenarioComponents(
        scenario=scenario,
        graph=graph,
        cost_module=CostModule(scenario.objective, graph, device=device),
        demand_sampler=DemandSampler(scenario.demand, graph, device=device),
        lead_time_module=LeadTimeModule(scenario.lead_time, graph, device=device),
        initial_inventory_template=build_scenario_initial_inventory_template(
            scenario.initial_state.inventory, scenario.supplier, graph, device
        ),
        device=device,
    )

    if scenario_bundle_digest(scenario.bundle_root) != scenario.digest:
        raise ValueError("Scenario bundle changed during component construction")
    return components


__all__ = [
    "GRAPH_INPUT_FILENAMES",
    "SCENARIO_COMPONENTS_DIGEST_ALGORITHM",
    "SCENARIO_COMPONENTS_DIGEST_SCHEMA_VERSION",
    "LoadedScenario",
    "ScenarioCatalog",
    "ScenarioComponents",
    "ScenarioConfig",
    "ScenarioReference",
    "load_scenario",
    "load_scenario_components",
    "resolve_scenario_bundle",
    "scenario_bundle_digest",
    "scenario_components_digest",
    "validate_scenario_consistency",
]
