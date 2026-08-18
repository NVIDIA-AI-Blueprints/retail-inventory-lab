"""Atomic, digest-bound simulator scenario bundles."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import torch
import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from inventory_lab.config.cost import CostConfig, ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig, DemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig, LeadTimeConfig
from inventory_lab.config.simulator import (
    InitialInventoryConfig,
    InitialStateConfig,
    SimulatorConfig,
    SupplierModelConfig,
)
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.graph.types import LANE_TYPE_MAP, CompiledGraph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.state import build_initial_inventory_fn

if TYPE_CHECKING:
    pass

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
    initial_inventory_fn: Any | None
    device: str


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)  # type: ignore[no-untyped-call]
        if key in mapping:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(  # type: ignore[no-untyped-call]
            value_node, deep=deep
        )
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
    manifest = ScenarioConfig.model_validate(
        _load_yaml_mapping(bundle_root / "scenario.yaml")
    )
    digest = scenario_bundle_digest(bundle_root)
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
        elif eligible and eligible != sku_ids:
            errors.append(
                f"Demand target_node '{name}' uses scalar values for a partial assortment"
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

    legacy_initial = InitialInventoryConfig.model_validate(
        {"sku_broadcast": "per_sku", **scenario.initial_state.inventory}
    )
    semantic_proxy = cast(
        SimulatorConfig,
        SimpleNamespace(initial_inventory=legacy_initial, supplier_model=scenario.supplier),
    )
    return ScenarioComponents(
        scenario=scenario,
        graph=graph,
        cost_module=CostModule(cast(CostConfig, scenario.objective), graph, device=device),
        demand_sampler=DemandSampler(cast(DemandConfig, scenario.demand), graph, device=device),
        lead_time_module=LeadTimeModule(
            cast(LeadTimeConfig, scenario.lead_time), graph, device=device
        ),
        initial_inventory_fn=build_initial_inventory_fn(semantic_proxy, graph, device),
        device=device,
    )


__all__ = [
    "GRAPH_INPUT_FILENAMES",
    "LoadedScenario",
    "ScenarioCatalog",
    "ScenarioComponents",
    "ScenarioConfig",
    "ScenarioReference",
    "load_scenario",
    "load_scenario_components",
    "resolve_scenario_bundle",
    "scenario_bundle_digest",
    "validate_scenario_consistency",
]
