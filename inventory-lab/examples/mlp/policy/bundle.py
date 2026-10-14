# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy-bundle serialization for the TorchRL-native MLP example."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.envs.observations import (
    POLICY_INPUT_FEATURE_ORDER,
    compute_obs_dim,
)
from inventory_lab.training.normalization import RUNNING_MEAN_STD_EPS

BUNDLE_DIGEST_SCHEMA_VERSION = 1
BUNDLE_DIGEST_ALGORITHM = "sha256"
POLICY_BUNDLE_SCHEMA_VERSION = 4
GRAPH_CONTRACT_SCHEMA_VERSION = 1
POLICY_FAMILY = "torchrl_native_mlp"
POLICY_BUNDLE_FIELDS = frozenset(
    {
        "schema_version",
        "policy_family",
        "actor_state_dict",
        "model_config",
        "observation_config",
        "observation_transform",
        "action_config",
        "policy_input_features",
        "graph_contract",
        "graph_name",
    }
)
MODEL_CONFIG_FIELDS = frozenset(
    {
        "obs_dim",
        "action_dim",
        "hidden_sizes",
        "activation",
        "log_std_min",
        "log_std_max",
    }
)
OBSERVATION_CONFIG_FIELDS = frozenset(
    {
        "inventory_scale",
        "pipeline_scale",
        "lost_sales_scale",
        "time_scale_steps",
        "mask_infinite_supplier_inventory",
        "normalize",
        "clip",
    }
)
ACTION_CONFIG_FIELDS = frozenset({"method", "scale", "round_to_int"})
POLICY_INPUT_FEATURE_FIELDS = frozenset({"order", "dimension"})
GRAPH_CONTRACT_FIELDS = frozenset(
    {
        "schema_version",
        "compiled_graph_id",
        "graph_name",
        "num_nodes",
        "num_edges",
        "num_skus",
        "num_actions",
        "node_id_to_idx",
        "edge_id_to_idx",
        "sku_id_to_idx",
        "node_idx_to_name",
        "node_name_to_idx",
        "retailer_mask",
        "supplier_mask",
        "retailer_indices",
        "edge_dst",
        "action_edge",
        "action_sku",
    }
)


@dataclass(frozen=True)
class PolicyBundleContext:
    """Experiment/env-derived pieces needed to build or load a policy bundle."""

    graph: Any
    observation_config: ObservationConstructionConfig
    action_config: ActionConfig
    obs_dim: int
    action_dim: int
    hidden_sizes: tuple[int, ...]
    activation: str
    log_std_min: float | None
    log_std_max: float | None


def load_checkpoint(checkpoint: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load a checkpoint or bundle mapping from disk."""
    if isinstance(checkpoint, Mapping):
        return dict(checkpoint)
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise TypeError(f"checkpoint must load to a dict, got {type(loaded).__name__}.")
    return loaded


def _digest_frame(tag: bytes, payload: bytes) -> bytes:
    return tag + len(payload).to_bytes(8, "big") + payload


def _canonical_bundle_value(value: Any) -> bytes:
    """Encode digest schema 1; see docs/config_schema.md for the byte contract."""
    scalar_tags = {type(None): b"n", bool: b"b", int: b"i", float: b"f", str: b"s"}
    if type(value) in scalar_tags:
        payload = json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        return _digest_frame(scalar_tags[type(value)], payload)
    if isinstance(value, Mapping):
        entries = []
        for key, item in value.items():
            if type(key) not in scalar_tags:
                raise TypeError("unsupported policy bundle digest mapping key")
            entries.append((_canonical_bundle_value(key), _canonical_bundle_value(item)))
        entries.sort(key=lambda entry: entry[0])
        return _digest_frame(b"m", b"".join(key + item for key, item in entries))
    if isinstance(value, (list, tuple)):
        return _digest_frame(b"q", b"".join(_canonical_bundle_value(item) for item in value))
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_quantized or value.device.type == "meta":
            raise TypeError("unsupported policy bundle digest tensor layout or storage")
        if sys.byteorder != "little":
            raise TypeError("policy bundle digest schema 1 requires little-endian tensor storage")
        cpu = value.detach().resolve_conj().resolve_neg().to(device="cpu").contiguous()
        # Flatten before the byte view: dtype views otherwise reject scalar tensors.
        raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
        return _digest_frame(
            b"t",
            _canonical_bundle_value(str(cpu.dtype).removeprefix("torch."))
            + _canonical_bundle_value(list(cpu.shape))
            + _digest_frame(b"r", raw),
        )
    raise TypeError(f"unsupported policy bundle digest value type: {type(value).__name__}")


def policy_bundle_digest(bundle: Mapping[str, Any]) -> str:
    """Hash all validated bundle content, independent of path, order and device."""
    validate_policy_bundle(bundle)
    encoded = (
        b"inventory-lab/mlp-bundle\0"
        + _canonical_bundle_value(BUNDLE_DIGEST_SCHEMA_VERSION)
        + _canonical_bundle_value(bundle)
    )
    return hashlib.sha256(encoded).hexdigest()


def context_from_bundle(
    bundle: Mapping[str, Any],
    *,
    device: torch.device,
) -> PolicyBundleContext:
    """Build inference context from a self-contained native MLP policy bundle."""
    validate_policy_bundle(bundle)
    model_config = model_config_from_bundle(bundle)
    graph = _graph_from_bundle(bundle, device=device)
    observation_config = _observation_config_from_bundle(bundle)
    action_config = _action_config_from_bundle(bundle)
    expected_obs_dim = compute_obs_dim(graph, observation_config)
    if int(model_config["obs_dim"]) != expected_obs_dim:
        raise ValueError(
            "policy bundle model_config.obs_dim does not match its graph and "
            f"mandatory observation layout: {model_config['obs_dim']} != "
            f"{expected_obs_dim}."
        )
    return PolicyBundleContext(
        graph=graph,
        observation_config=observation_config,
        action_config=action_config,
        obs_dim=int(model_config["obs_dim"]),
        action_dim=int(model_config["action_dim"]),
        hidden_sizes=tuple(int(size) for size in model_config["hidden_sizes"]),
        activation=str(model_config["activation"]),
        log_std_min=_optional_float(model_config.get("log_std_min")),
        log_std_max=_optional_float(model_config.get("log_std_max")),
    )


def is_policy_bundle(checkpoint: Mapping[str, Any]) -> bool:
    """Return True when a mapping is a native MLP policy bundle."""
    return checkpoint.get("policy_family") == POLICY_FAMILY and "actor_state_dict" in checkpoint


def validate_policy_bundle(bundle: Mapping[str, Any]) -> None:
    """Validate the top-level native MLP policy-bundle marker fields."""
    _validate_exact_fields(bundle, expected=POLICY_BUNDLE_FIELDS, name="schema")
    if bundle.get("schema_version") != POLICY_BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"policy bundle schema_version must be {POLICY_BUNDLE_SCHEMA_VERSION}.")
    if bundle.get("policy_family") != POLICY_FAMILY:
        raise ValueError(f"policy bundle must have policy_family={POLICY_FAMILY!r}.")
    actor_state_from_bundle(bundle)
    policy_input_features = bundle.get("policy_input_features")
    if not isinstance(policy_input_features, Mapping):
        raise ValueError("policy bundle is missing policy_input_features.")
    _validate_exact_fields(
        policy_input_features,
        expected=POLICY_INPUT_FEATURE_FIELDS,
        name="policy_input_features",
    )
    if tuple(policy_input_features["order"]) != POLICY_INPUT_FEATURE_ORDER:
        raise ValueError("policy bundle policy_input_features.order is invalid.")
    dimension = policy_input_features["dimension"]
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        raise ValueError("policy bundle policy_input_features.dimension must be a positive integer.")
    contract = bundle.get("graph_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("policy bundle is missing graph_contract.")
    _validate_graph_contract(contract)
    if bundle["graph_name"] != contract["graph_name"]:
        raise ValueError(
            "policy bundle graph_name does not match graph_contract.graph_name"
        )
    # Exact persisted schemas are established before any tensor materialization.
    model_config = model_config_from_bundle(bundle)
    _validate_model_config(model_config)
    observation_config = _observation_config_from_bundle(bundle)
    _action_config_from_bundle(bundle)
    graph = _graph_from_contract(contract, device=torch.device("cpu"))
    expected_obs_dim = compute_obs_dim(graph, observation_config)
    if int(model_config["obs_dim"]) != expected_obs_dim:
        raise ValueError(
            "policy bundle model_config.obs_dim does not match its graph and "
            f"observation_config: {model_config['obs_dim']} != {expected_obs_dim}."
        )
    if int(model_config["action_dim"]) != graph.num_actions:
        raise ValueError(
            "policy bundle model_config.action_dim does not match its graph: "
            f"{model_config['action_dim']} != {graph.num_actions}."
        )
    expected_feature_dim = _policy_input_feature_dim_for_graph(graph)
    if dimension != expected_feature_dim:
        raise ValueError(
            "policy bundle policy_input_features.dimension does not match its "
            f"graph layout: {dimension} != {expected_feature_dim}."
        )
    _validate_observation_transform(
        bundle.get("observation_transform"),
        obs_dim=int(model_config["obs_dim"]),
        observation_config=observation_config,
    )


def validate_policy_bundle_for_scenario(
    bundle: Mapping[str, Any],
    *,
    scenario_components: ScenarioComponents,
    observation: ObservationConstructionConfig | None = None,
    action_decoder: ActionConfig | None = None,
) -> None:
    """Reject graph or caller-neural conflicts before environment allocation."""
    validate_policy_bundle(bundle)
    contract = bundle["graph_contract"]
    assert isinstance(contract, Mapping)
    graph = scenario_components.graph
    comparisons = {
        "compiled_graph_id": getattr(graph, "compiled_graph_id", None),
        "graph_name": getattr(graph, "graph_name", None),
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "num_skus": graph.num_skus,
        "num_actions": graph.num_actions,
        "node_id_to_idx": dict(graph.node_id_to_idx),
        "edge_id_to_idx": dict(graph.edge_id_to_idx),
        "sku_id_to_idx": dict(graph.sku_id_to_idx),
        "node_idx_to_name": dict(graph.node_idx_to_name),
        "node_name_to_idx": dict(graph.node_name_to_idx),
    }
    for key, actual in comparisons.items():
        if contract.get(key) != actual:
            raise ValueError(f"policy bundle graph_contract.{key} does not match scenario graph")
    tensor_comparisons = {
        "retailer_mask": graph.retailer_mask,
        "supplier_mask": graph.supplier_mask,
        "retailer_indices": graph.retailer_indices,
        "edge_dst": graph.edge_dst,
        "action_edge": graph.action_edge,
        "action_sku": graph.action_sku,
    }
    for key, actual in tensor_comparisons.items():
        bundled = _graph_tensor(contract, key, actual.dtype, torch.device("cpu"))
        if not torch.equal(bundled, actual.detach().cpu()):
            raise ValueError(f"policy bundle graph_contract.{key} does not match scenario graph")

    bundled_observation = _observation_config_from_bundle(bundle)
    if observation is not None and observation != bundled_observation:
        raise ValueError("caller observation configuration conflicts with the policy bundle")
    bundled_action = _action_config_from_bundle(bundle)
    if action_decoder is not None and action_decoder != bundled_action:
        raise ValueError("caller action decoder conflicts with the policy bundle")

    model_config = model_config_from_bundle(bundle)
    expected_obs_dim = compute_obs_dim(graph, bundled_observation)
    if int(model_config["obs_dim"]) != expected_obs_dim:
        raise ValueError("policy bundle observation dimension does not match scenario graph")
    if int(model_config["action_dim"]) != graph.num_actions:
        raise ValueError("policy bundle action dimension does not match scenario graph")


def _validate_model_config(config: Mapping[str, Any]) -> None:
    _validate_exact_fields(config, expected=MODEL_CONFIG_FIELDS, name="model_config")
    for key in ("obs_dim", "action_dim"):
        value = config[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"policy bundle model_config.{key} must be positive")
    hidden_sizes = config["hidden_sizes"]
    if (
        not isinstance(hidden_sizes, (list, tuple))
        or not hidden_sizes
        or any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in hidden_sizes)
    ):
        raise ValueError("policy bundle model_config.hidden_sizes must be positive integers")
    if config["activation"] not in {"relu", "tanh", "elu", "leaky_relu"}:
        raise ValueError("policy bundle model_config.activation is invalid")
    log_std_min = _optional_finite_float(config["log_std_min"], name="log_std_min")
    log_std_max = _optional_finite_float(config["log_std_max"], name="log_std_max")
    if log_std_min is not None and log_std_max is not None and log_std_min > log_std_max:
        raise ValueError("policy bundle model_config.log_std_min must be <= log_std_max")


def _validate_observation_transform(
    state: Any,
    *,
    obs_dim: int,
    observation_config: ObservationConstructionConfig,
) -> None:
    transform_required = observation_config.normalize or observation_config.clip is not None
    if state is None:
        if transform_required:
            raise ValueError("policy bundle observation_transform is required by observation_config")
        return
    if not isinstance(state, Mapping):
        raise ValueError("policy bundle observation_transform must be a mapping")
    if not transform_required:
        raise ValueError("policy bundle observation_transform is forbidden by observation_config")
    unknown = sorted(set(state) - {"running_mean_std", "clip"})
    if unknown:
        raise ValueError(f"policy bundle observation_transform has unknown fields: {unknown}")
    running = state.get("running_mean_std")
    if observation_config.normalize:
        if running is None:
            raise ValueError("policy bundle running_mean_std is required when observation normalization is enabled")
        if not isinstance(running, Mapping):
            raise ValueError("policy bundle running_mean_std must be a mapping")
        unknown_running = sorted(set(running) - {"mean", "var", "count", "eps"})
        if unknown_running:
            raise ValueError(f"policy bundle running_mean_std has unknown fields: {unknown_running}")
        for key in ("mean", "var", "count", "eps"):
            if key not in running:
                raise ValueError(f"policy bundle running_mean_std is missing {key}")
        mean = torch.as_tensor(running["mean"], dtype=torch.float32)
        var = torch.as_tensor(running["var"], dtype=torch.float32)
        count = torch.as_tensor(running["count"], dtype=torch.float64)
        if mean.shape != (obs_dim,) or var.shape != (obs_dim,):
            raise ValueError("policy bundle normalization shape does not match obs_dim")
        if count.numel() != 1 or not torch.isfinite(count).all() or bool((count < 0).any()):
            raise ValueError("policy bundle normalization count is invalid")
        if not torch.isfinite(mean).all() or not torch.isfinite(var).all() or bool((var < 0).any()):
            raise ValueError("policy bundle normalization state is invalid")
        eps = running["eps"]
        if (
            not isinstance(eps, (int, float))
            or isinstance(eps, bool)
            or not math.isfinite(float(eps))
            or float(eps) <= 0
        ):
            raise ValueError("policy bundle normalization eps must be finite and positive")
    elif running is not None:
        raise ValueError("policy bundle running_mean_std is forbidden when observation normalization is disabled")
    clip = state.get("clip")
    if observation_config.clip is not None:
        if clip is None:
            raise ValueError("policy bundle observation clip is required by observation_config")
        if not isinstance(clip, Mapping):
            raise ValueError("policy bundle observation clip must be a mapping")
        unknown_clip = sorted(set(clip) - {"low", "high"})
        if unknown_clip:
            raise ValueError(f"policy bundle observation clip has unknown fields: {unknown_clip}")
        low = clip.get("low")
        high = clip.get("high")
        bounds: dict[str, torch.Tensor] = {}
        for name, value in (("low", low), ("high", high)):
            if value is None:
                raise ValueError(f"policy bundle observation clip is missing {name}")
            try:
                bound = torch.as_tensor(value)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(f"policy bundle observation clip {name} must be numeric") from exc
            if bound.dtype == torch.bool or (
                not (bound.dtype.is_floating_point or bound.dtype.is_complex)
                and bound.dtype
                not in (
                    torch.uint8,
                    torch.int8,
                    torch.int16,
                    torch.int32,
                    torch.int64,
                )
            ):
                raise ValueError(f"policy bundle observation clip {name} must be numeric")
            if bound.is_complex() or not torch.isfinite(bound).all():
                raise ValueError(f"policy bundle observation clip {name} must be finite")
            if bound.ndim > 1 or bound.numel() not in (1, obs_dim):
                raise ValueError(f"policy bundle observation clip {name} has invalid shape")
            bounds[name] = bound.reshape(-1)
        expected_clip = torch.tensor(float(observation_config.clip), dtype=torch.float32)
        expected_bounds = {"low": -expected_clip, "high": expected_clip}
        for name, bound in bounds.items():
            if not torch.equal(
                bound.to(dtype=torch.float32),
                expected_bounds[name].expand(bound.numel()),
            ):
                raise ValueError("policy bundle observation clip does not match observation_config")
    elif clip is not None:
        raise ValueError("policy bundle observation clip is forbidden when observation_config.clip is null")


def actor_state_from_bundle(bundle: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the actor state dict from a native MLP policy bundle."""
    state = bundle.get("actor_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("policy bundle actor_state_dict must be a mapping.")
    return state


def unwrap_ddp_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the DDP-wrapped state keys saved by distributed training."""
    return {
        str(key).replace(".module.module.", ".module.").replace(".shared.module.", ".shared."): value
        for key, value in state.items()
    }


def model_config_from_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Return actor construction config from a native MLP policy bundle."""
    raw_config = bundle.get("model_config")
    if isinstance(raw_config, Mapping):
        return dict(raw_config)
    raise ValueError("policy bundle is missing model_config.")


def policy_bundle_from_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    context: PolicyBundleContext | None = None,
) -> dict[str, Any]:
    """Normalize a full Trainer checkpoint or stripped bundle to bundle shape."""
    if is_policy_bundle(checkpoint):
        validate_policy_bundle(checkpoint)
        return dict(checkpoint)
    if context is None:
        raise ValueError(
            "env or experiment context is required to build a self-contained "
            "native MLP policy bundle from a Trainer checkpoint."
        )
    actor_state = _actor_state_from_trainer_checkpoint(checkpoint)
    bundle = {
        "schema_version": POLICY_BUNDLE_SCHEMA_VERSION,
        "policy_family": POLICY_FAMILY,
        "actor_state_dict": _state_to_cpu(unwrap_ddp_state_dict(actor_state)),
        "model_config": _model_config_from_context(context),
        "observation_config": context.observation_config.model_dump(mode="json"),
        "policy_input_features": {
            "order": list(POLICY_INPUT_FEATURE_ORDER),
            "dimension": _policy_input_feature_dim(context),
        },
        "observation_transform": _observation_transform_state_from_trainer(
            checkpoint,
            context=context,
        ),
        "action_config": context.action_config.model_dump(mode="json"),
        "graph_contract": _graph_contract_from_context(context),
        "graph_name": _graph_name(context=context, checkpoint=checkpoint),
    }
    validate_policy_bundle(bundle)
    return bundle


def save_policy_bundle(
    checkpoint: str | Path | Mapping[str, Any],
    output_path: str | Path,
    *,
    context: PolicyBundleContext | None = None,
) -> Path:
    """Write a native MLP inference bundle derived from a checkpoint."""
    checkpoint_dict = load_checkpoint(checkpoint)
    if is_policy_bundle(checkpoint_dict):
        validate_policy_bundle(checkpoint_dict)
        bundle = checkpoint_dict
    else:
        if context is None:
            raise ValueError("context is required when exporting a trainer checkpoint")
        bundle = policy_bundle_from_checkpoint(checkpoint_dict, context=context)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)
    return output_path


def _actor_state_from_trainer_checkpoint(
    checkpoint: Mapping[str, Any],
) -> Mapping[str, Any]:
    collector = checkpoint.get("collector")
    if not isinstance(collector, Mapping):
        raise ValueError("expected a native TorchRL Trainer checkpoint with a collector state.")
    policy_state = collector.get("policy_state_dict")
    if isinstance(policy_state, Mapping):
        return policy_state
    raise ValueError(
        "native TorchRL Trainer checkpoint does not contain an actor state. Expected collector.policy_state_dict."
    )


def _model_config_from_context(context: PolicyBundleContext) -> dict[str, Any]:
    return {
        "obs_dim": context.obs_dim,
        "action_dim": context.action_dim,
        "hidden_sizes": list(context.hidden_sizes),
        "activation": context.activation,
        "log_std_min": context.log_std_min,
        "log_std_max": context.log_std_max,
    }


def _policy_input_feature_dim(context: PolicyBundleContext) -> int:
    """Return the mandatory policy-input suffix width recorded in bundles."""
    return _policy_input_feature_dim_for_graph(context.graph)


def _policy_input_feature_dim_for_graph(graph: Any) -> int:
    """Derive the mandatory policy-input suffix width from graph layout."""
    num_nodes = int(graph.num_nodes)
    num_edges = int(graph.num_edges)
    num_skus = int(graph.num_skus)
    num_retailers = int(graph.retailer_mask.sum().item())
    return (
        2 * num_retailers * num_skus
        + 2 * num_edges
        + num_nodes * num_skus
        + num_retailers * num_skus
        + num_edges
        + 2 * num_edges * num_skus
    )


def _action_config_from_bundle(bundle: Mapping[str, Any]) -> ActionConfig:
    raw_config = bundle.get("action_config")
    if isinstance(raw_config, Mapping):
        _validate_exact_fields(raw_config, expected=ACTION_CONFIG_FIELDS, name="action_config")
        try:
            action = ActionConfig.model_validate(dict(raw_config), strict=True)
        except ValueError as exc:
            raise ValueError("policy bundle action_config is invalid") from exc
        return action
    raise ValueError("policy bundle is missing action_config.")


def _observation_config_from_bundle(
    bundle: Mapping[str, Any],
) -> ObservationConstructionConfig:
    raw_config = bundle.get("observation_config")
    if isinstance(raw_config, Mapping):
        _validate_exact_fields(
            raw_config,
            expected=OBSERVATION_CONFIG_FIELDS,
            name="observation_config",
        )
        try:
            return ObservationConstructionConfig.model_validate(dict(raw_config), strict=True)
        except ValueError as exc:
            raise ValueError("policy bundle observation_config is invalid") from exc
    raise ValueError("policy bundle is missing observation_config.")


def _graph_contract_from_context(context: PolicyBundleContext) -> dict[str, Any]:
    graph = context.graph
    return {
        "schema_version": GRAPH_CONTRACT_SCHEMA_VERSION,
        "compiled_graph_id": getattr(graph, "compiled_graph_id", None),
        "graph_name": getattr(graph, "graph_name", None),
        "num_nodes": int(graph.num_nodes),
        "num_edges": int(graph.num_edges),
        "num_skus": int(graph.num_skus),
        "num_actions": int(graph.num_actions),
        "node_id_to_idx": dict(graph.node_id_to_idx),
        "edge_id_to_idx": dict(graph.edge_id_to_idx),
        "sku_id_to_idx": dict(graph.sku_id_to_idx),
        "node_idx_to_name": dict(graph.node_idx_to_name),
        "node_name_to_idx": dict(graph.node_name_to_idx),
        "retailer_mask": graph.retailer_mask.detach().cpu(),
        "supplier_mask": graph.supplier_mask.detach().cpu(),
        "retailer_indices": graph.retailer_indices.detach().cpu(),
        "edge_dst": graph.edge_dst.detach().cpu(),
        "action_edge": graph.action_edge.detach().cpu(),
        "action_sku": graph.action_sku.detach().cpu(),
    }


def _graph_from_bundle(
    bundle: Mapping[str, Any],
    *,
    device: torch.device,
) -> SimpleNamespace:
    contract = bundle.get("graph_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("policy bundle is missing graph_contract.")
    _validate_graph_contract(contract)
    return _graph_from_contract(contract, device=device)


def _graph_from_contract(
    contract: Mapping[str, Any],
    *,
    device: torch.device,
) -> SimpleNamespace:
    """Materialize a graph only after its schema-4 contract is exact."""
    _validate_graph_contract(contract)
    return SimpleNamespace(
        compiled_graph_id=contract["compiled_graph_id"],
        graph_name=contract["graph_name"],
        num_nodes=int(contract["num_nodes"]),
        num_edges=int(contract["num_edges"]),
        num_skus=int(contract["num_skus"]),
        num_actions=int(contract["num_actions"]),
        node_id_to_idx=dict(contract["node_id_to_idx"]),
        edge_id_to_idx=dict(contract["edge_id_to_idx"]),
        sku_id_to_idx=dict(contract["sku_id_to_idx"]),
        node_idx_to_name=dict(contract["node_idx_to_name"]),
        node_name_to_idx=dict(contract["node_name_to_idx"]),
        retailer_mask=_graph_tensor(contract, "retailer_mask", torch.bool, device),
        supplier_mask=_graph_tensor(contract, "supplier_mask", torch.bool, device),
        retailer_indices=_graph_tensor(contract, "retailer_indices", torch.long, device),
        edge_dst=_graph_tensor(contract, "edge_dst", torch.long, device),
        action_edge=_graph_tensor(contract, "action_edge", torch.long, device),
        action_sku=_graph_tensor(contract, "action_sku", torch.long, device),
        device=device,
    )


def _graph_name(
    *,
    context: PolicyBundleContext,
    checkpoint: Mapping[str, Any],
) -> str | None:
    graph_name = checkpoint.get("graph_name")
    if isinstance(graph_name, str):
        return graph_name
    name = getattr(context.graph, "graph_name", None)
    return name if isinstance(name, str) else None


def _observation_transform_state_from_trainer(
    checkpoint: Mapping[str, Any],
    *,
    context: PolicyBundleContext,
) -> dict[str, Any] | None:
    collector = checkpoint.get("collector")
    if not isinstance(collector, Mapping):
        return None
    env_state = collector.get("env_state_dict")
    if not isinstance(env_state, Mapping):
        return None
    transform: dict[str, Any] = {}
    stats = _running_mean_std_observation_stats(env_state)
    if stats is not None:
        mean, var, count, eps = stats
        transform["running_mean_std"] = {
            "mean": mean.detach().cpu(),
            "var": var.detach().cpu(),
            "count": count.detach().cpu(),
            "eps": eps,
        }

    clip_bounds = _observation_clip_bounds(context)
    if clip_bounds is not None:
        clip_low, clip_high = clip_bounds
        transform["clip"] = {
            "low": None if clip_low is None else clip_low.detach().cpu(),
            "high": None if clip_high is None else clip_high.detach().cpu(),
        }
    return transform or None


def _running_mean_std_observation_stats(
    env_state: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    for key, extra_state in env_state.items():
        if not (isinstance(key, str) and key.endswith("._extra_state")):
            continue
        if not isinstance(extra_state, Mapping):
            continue
        if extra_state.get("normalization") != "running_mean_std":
            continue
        in_keys = tuple(str(in_key) for in_key in extra_state.get("in_keys", ()))
        if "observation" not in in_keys:
            continue
        initialized = extra_state.get("initialized", torch.tensor(False))
        if not bool(torch.as_tensor(initialized).item()):
            return None
        mean = extra_state.get("mean")
        var = extra_state.get("var")
        count = extra_state.get("count")
        if not (isinstance(mean, torch.Tensor) and isinstance(var, torch.Tensor) and isinstance(count, torch.Tensor)):
            continue
        return mean, var, count, float(extra_state.get("eps", RUNNING_MEAN_STD_EPS))
    return None


def _observation_clip_bounds(
    context: PolicyBundleContext,
) -> tuple[torch.Tensor | None, torch.Tensor | None] | None:
    clip = context.observation_config.clip
    if clip is None:
        return None
    return torch.tensor(-float(clip)), torch.tensor(float(clip))


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _optional_finite_float(value: Any, *, name: str) -> float | None:
    if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)):
        raise ValueError(f"policy bundle model_config.{name} must be numeric")
    resolved = _optional_float(value)
    if resolved is not None and not math.isfinite(resolved):
        raise ValueError(f"policy bundle model_config.{name} must be finite")
    return resolved


def _graph_tensor(
    mapping: Mapping[str, Any],
    key: str,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    value = mapping[key]
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, dtype=dtype, device=device)


def _validate_graph_contract(contract: Mapping[str, Any]) -> None:
    """Validate raw graph encodings before dtype conversion or policy allocation."""
    _validate_exact_fields(
        contract,
        expected=GRAPH_CONTRACT_FIELDS,
        name="graph_contract",
    )
    if contract["schema_version"] != GRAPH_CONTRACT_SCHEMA_VERSION:
        raise ValueError(
            "policy bundle graph_contract.schema_version must be "
            f"{GRAPH_CONTRACT_SCHEMA_VERSION}."
        )
    for key in ("num_nodes", "num_edges", "num_skus", "num_actions"):
        value = contract[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"policy bundle graph_contract.{key} must be a positive integer")

    num_nodes = contract["num_nodes"]
    num_edges = contract["num_edges"]
    num_skus = contract["num_skus"]
    num_actions = contract["num_actions"]
    for key in ("compiled_graph_id", "graph_name"):
        value = contract[key]
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"policy bundle graph_contract.{key} must be a non-empty string"
            )

    _validate_id_to_index_mapping(
        contract,
        key="node_id_to_idx",
        length=num_nodes,
        id_type=int,
    )
    _validate_id_to_index_mapping(
        contract,
        key="edge_id_to_idx",
        length=num_edges,
        id_type=str,
    )
    _validate_id_to_index_mapping(
        contract,
        key="sku_id_to_idx",
        length=num_skus,
        id_type=int,
    )
    node_idx_to_name = contract["node_idx_to_name"]
    if not isinstance(node_idx_to_name, Mapping):
        raise ValueError(
            "policy bundle graph_contract.node_idx_to_name must be a mapping"
        )
    if any(
        not isinstance(index, int) or isinstance(index, bool)
        for index in node_idx_to_name
    ):
        raise ValueError(
            "policy bundle graph_contract.node_idx_to_name must use integer indices"
        )
    if set(node_idx_to_name) != set(range(num_nodes)):
        raise ValueError(
            "policy bundle graph_contract.node_idx_to_name must contain every "
            "node index exactly once"
        )
    node_names = tuple(node_idx_to_name.values())
    if any(not isinstance(name, str) or not name for name in node_names):
        raise ValueError(
            "policy bundle graph_contract.node_idx_to_name must contain non-empty names"
        )
    if len(set(node_names)) != num_nodes:
        raise ValueError(
            "policy bundle graph_contract.node_idx_to_name must contain unique names"
        )
    node_name_to_idx = contract["node_name_to_idx"]
    if not isinstance(node_name_to_idx, Mapping):
        raise ValueError(
            "policy bundle graph_contract.node_name_to_idx must be a mapping"
        )
    if any(
        not isinstance(name, str) or not name
        for name in node_name_to_idx
    ):
        raise ValueError(
            "policy bundle graph_contract.node_name_to_idx must use non-empty names"
        )
    if any(
        not isinstance(index, int) or isinstance(index, bool)
        for index in node_name_to_idx.values()
    ):
        raise ValueError(
            "policy bundle graph_contract.node_name_to_idx must map names to integer indices"
        )
    if node_name_to_idx != {
        name: index for index, name in node_idx_to_name.items()
    }:
        raise ValueError(
            "policy bundle graph_contract.node_name_to_idx must be the exact "
            "inverse of node_idx_to_name"
        )

    retailer_mask = _validate_graph_tensor_encoding(
        contract,
        key="retailer_mask",
        length=num_nodes,
        kind="bool",
    )
    _validate_graph_tensor_encoding(
        contract,
        key="supplier_mask",
        length=num_nodes,
        kind="bool",
    )
    retailer_indices = _validate_graph_tensor_encoding(
        contract,
        key="retailer_indices",
        length=int(retailer_mask.sum().item()),
        kind="index",
        upper_bound=num_nodes,
    )
    expected_retailer_indices = torch.where(retailer_mask)[0]
    if not torch.equal(retailer_indices, expected_retailer_indices):
        raise ValueError(
            "policy bundle graph_contract.retailer_indices does not match retailer_mask"
        )
    _validate_graph_tensor_encoding(
        contract,
        key="edge_dst",
        length=num_edges,
        kind="index",
        upper_bound=num_nodes,
    )
    _validate_graph_tensor_encoding(
        contract,
        key="action_edge",
        length=num_actions,
        kind="index",
        upper_bound=num_edges,
    )
    _validate_graph_tensor_encoding(
        contract,
        key="action_sku",
        length=num_actions,
        kind="index",
        upper_bound=num_skus,
    )


def _validate_id_to_index_mapping(
    contract: Mapping[str, Any],
    *,
    key: str,
    length: int,
    id_type: type[int] | type[str],
) -> None:
    mapping = contract[key]
    if not isinstance(mapping, Mapping):
        raise ValueError(f"policy bundle graph_contract.{key} must be a mapping")
    if len(mapping) != length:
        raise ValueError(
            f"policy bundle graph_contract.{key} must contain {length} entries"
        )
    if any(
        not isinstance(identifier, id_type)
        or isinstance(identifier, bool)
        or (id_type is str and not identifier)
        for identifier in mapping
    ):
        expected = "non-empty string" if id_type is str else "integer"
        raise ValueError(
            f"policy bundle graph_contract.{key} must use {expected} identifiers"
        )
    if any(
        not isinstance(index, int) or isinstance(index, bool)
        for index in mapping.values()
    ) or set(mapping.values()) != set(range(length)):
        raise ValueError(
            f"policy bundle graph_contract.{key} must map uniquely onto "
            f"indices 0..{length - 1}"
        )


def _validate_graph_tensor_encoding(
    contract: Mapping[str, Any],
    *,
    key: str,
    length: int,
    kind: str,
    upper_bound: int | None = None,
) -> torch.Tensor:
    value = contract[key]
    if isinstance(value, torch.Tensor):
        expected_dtype = torch.bool if kind == "bool" else torch.int64
        if value.dtype != expected_dtype:
            raise ValueError(
                f"policy bundle graph_contract.{key} must use {expected_dtype} values"
            )
        if value.ndim != 1 or value.shape[0] != length:
            raise ValueError(
                f"policy bundle graph_contract.{key} must have shape ({length},)"
            )
        if kind == "index" and (
            upper_bound is None
            or bool((value < 0).any())
            or bool((value >= upper_bound).any())
        ):
            raise ValueError(
                f"policy bundle graph_contract.{key} contains out-of-range indices"
            )
        return value.detach().cpu()
    elif isinstance(value, (list, tuple)):
        if len(value) != length:
            raise ValueError(
                f"policy bundle graph_contract.{key} must have shape ({length},)"
            )
        if kind == "bool":
            if any(not isinstance(item, bool) for item in value):
                raise ValueError(
                    f"policy bundle graph_contract.{key} must contain Boolean values"
                )
            encoded = torch.tensor(value, dtype=torch.bool)
        else:
            if any(not isinstance(item, int) or isinstance(item, bool) for item in value):
                raise ValueError(
                    f"policy bundle graph_contract.{key} must contain integer indices"
                )
            if upper_bound is None or any(
                item < 0 or item >= upper_bound for item in value
            ):
                raise ValueError(
                    f"policy bundle graph_contract.{key} contains out-of-range indices"
                )
            encoded = torch.tensor(value, dtype=torch.int64)
    else:
        raise ValueError(
            f"policy bundle graph_contract.{key} must be a tensor or sequence"
        )
    return encoded


def _validate_exact_fields(
    mapping: Mapping[str, Any],
    *,
    expected: frozenset[str],
    name: str,
) -> None:
    missing = sorted(expected - set(mapping))
    if missing:
        raise ValueError(f"policy bundle {name} is missing fields: {missing}")
    unknown = sorted(set(mapping) - expected)
    if unknown:
        raise ValueError(f"policy bundle {name} has unknown fields: {unknown}")


def _state_to_cpu(state: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _value_to_cpu(value) for key, value in state.items()}


def _value_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return _state_to_cpu(value)
    return value


__all__ = [
    "BUNDLE_DIGEST_ALGORITHM",
    "BUNDLE_DIGEST_SCHEMA_VERSION",
    "GRAPH_CONTRACT_SCHEMA_VERSION",
    "POLICY_BUNDLE_SCHEMA_VERSION",
    "POLICY_FAMILY",
    "PolicyBundleContext",
    "actor_state_from_bundle",
    "context_from_bundle",
    "is_policy_bundle",
    "load_checkpoint",
    "model_config_from_bundle",
    "policy_bundle_digest",
    "policy_bundle_from_checkpoint",
    "save_policy_bundle",
    "unwrap_ddp_state_dict",
    "validate_policy_bundle",
    "validate_policy_bundle_for_scenario",
]
