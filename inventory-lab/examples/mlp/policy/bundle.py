"""Policy-bundle serialization for the TorchRL-native MLP example."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from inventory_lab.config.experiment import ExperimentConfig, load_experiment
from inventory_lab.envs import make_training_observation_config, make_vec_env
from inventory_lab.envs.actions import NonNegativityMethod
from inventory_lab.envs.observations import (
    POLICY_INPUT_FEATURE_ORDER,
    ObservationConfig,
    compute_obs_dim,
)
from inventory_lab.training.normalization import RUNNING_MEAN_STD_EPS

POLICY_BUNDLE_SCHEMA_VERSION = 2
GRAPH_CONTRACT_SCHEMA_VERSION = 1
POLICY_FAMILY = "torchrl_native_mlp"


@dataclass(frozen=True)
class PolicyBundleContext:
    """Experiment/env-derived pieces needed to build or load a policy bundle."""

    experiment: ExperimentConfig | None
    graph: Any
    obs_config: ObservationConfig
    action_method: NonNegativityMethod
    action_scale: float
    action_round_to_int: bool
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


def resolve_device(
    *,
    device: torch.device | str | None,
    env: object | None,
) -> torch.device:
    """Resolve the device requested for loading a checkpoint or bundle."""
    if device is not None:
        return torch.device(device)
    env_device = getattr(env, "device", None)
    if env_device is not None:
        return torch.device(env_device)
    return torch.device("cpu")


def resolve_bundle_context(
    *,
    env: object | None,
    experiment: str | Path | ExperimentConfig | None,
    device: torch.device,
) -> PolicyBundleContext:
    """Resolve experiment/env context needed to export a bundle from a checkpoint."""
    if env is not None:
        return context_from_env(env)
    if experiment is None:
        raise ValueError("env or experiment is required for native MLP inference.")
    experiment_config = (
        experiment
        if isinstance(experiment, ExperimentConfig)
        else load_experiment(experiment)
    )
    action_config = experiment_config.training.action
    vec_env = make_vec_env(
        experiment=experiment_config,
        num_envs=1,
        device=str(device),
        obs_config=make_training_observation_config(experiment_config),
        action_scale=action_config.scale,
        action_round_to_int=action_config.round_to_int,
    )
    try:
        return context_from_env(vec_env)
    finally:
        vec_env.close()


def context_from_env(env: object) -> PolicyBundleContext:
    """Build bundle context from an inventory env instance."""
    source_env = getattr(env, "vec_env", env)
    experiment = getattr(source_env, "experiment", None)
    if not isinstance(experiment, ExperimentConfig):
        raise ValueError("env must expose an ExperimentConfig via env.experiment.")
    training = experiment.training.training
    policy = experiment.training.policy
    return PolicyBundleContext(
        experiment=experiment,
        graph=source_env.graph,
        obs_config=source_env.obs_config,
        action_method=source_env.action_method,
        action_scale=float(source_env.action_scale),
        action_round_to_int=bool(source_env.action_round_to_int),
        obs_dim=int(source_env.observation_dim),
        action_dim=int(source_env.num_actions),
        hidden_sizes=tuple(int(size) for size in policy.hidden_sizes),
        activation=policy.activation,
        log_std_min=training.log_std_min,
        log_std_max=training.log_std_max,
    )


def context_from_bundle(
    bundle: Mapping[str, Any],
    *,
    device: torch.device,
) -> PolicyBundleContext:
    """Build inference context from a self-contained native MLP policy bundle."""
    model_config = model_config_from_bundle(bundle)
    graph = _graph_from_bundle(bundle, device=device)
    obs_config = _observation_config_from_bundle(bundle)
    action_method, action_scale, action_round_to_int = _action_values_from_bundle(bundle)
    expected_obs_dim = compute_obs_dim(graph, obs_config)
    if int(model_config["obs_dim"]) != expected_obs_dim:
        raise ValueError(
            "policy bundle model_config.obs_dim does not match its graph and "
            f"mandatory observation layout: {model_config['obs_dim']} != "
            f"{expected_obs_dim}."
        )
    return PolicyBundleContext(
        experiment=None,
        graph=graph,
        obs_config=obs_config,
        action_method=action_method,
        action_scale=action_scale,
        action_round_to_int=action_round_to_int,
        obs_dim=int(model_config["obs_dim"]),
        action_dim=int(model_config["action_dim"]),
        hidden_sizes=tuple(int(size) for size in model_config["hidden_sizes"]),
        activation=str(model_config["activation"]),
        log_std_min=_optional_float(model_config.get("log_std_min")),
        log_std_max=_optional_float(model_config.get("log_std_max")),
    )


def is_policy_bundle(checkpoint: Mapping[str, Any]) -> bool:
    """Return True when a mapping is a native MLP policy bundle."""
    return (
        checkpoint.get("policy_family") == POLICY_FAMILY
        and "actor_state_dict" in checkpoint
    )


def validate_policy_bundle(bundle: Mapping[str, Any]) -> None:
    """Validate the top-level native MLP policy-bundle marker fields."""
    if bundle.get("schema_version") != POLICY_BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            "policy bundle schema_version must be "
            f"{POLICY_BUNDLE_SCHEMA_VERSION}."
        )
    if bundle.get("policy_family") != POLICY_FAMILY:
        raise ValueError(
            f"policy bundle must have policy_family={POLICY_FAMILY!r}."
        )
    if "actor_state_dict" not in bundle:
        raise ValueError("policy bundle is missing actor_state_dict.")
    policy_input_features = bundle.get("policy_input_features")
    if not isinstance(policy_input_features, Mapping):
        raise ValueError("policy bundle is missing policy_input_features.")
    if tuple(policy_input_features.get("order", ())) != POLICY_INPUT_FEATURE_ORDER:
        raise ValueError("policy bundle policy_input_features.order is invalid.")
    dimension = policy_input_features.get("dimension")
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        raise ValueError(
            "policy bundle policy_input_features.dimension must be a positive integer."
        )


def actor_state_from_bundle(bundle: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the actor state dict from a native MLP policy bundle."""
    state = bundle.get("actor_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("policy bundle actor_state_dict must be a mapping.")
    return state


def unwrap_ddp_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the DDP-wrapped state keys saved by distributed training."""
    return {
        str(key)
        .replace(".module.module.", ".module.")
        .replace(".shared.module.", ".shared."): value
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
        return dict(checkpoint)
    if context is None:
        raise ValueError(
            "env or experiment context is required to build a self-contained "
            "native MLP policy bundle from a Trainer checkpoint."
        )
    actor_state = _actor_state_from_trainer_checkpoint(checkpoint)
    return {
        "schema_version": POLICY_BUNDLE_SCHEMA_VERSION,
        "policy_family": POLICY_FAMILY,
        "actor_state_dict": _state_to_cpu(unwrap_ddp_state_dict(actor_state)),
        "model_config": _model_config_from_context(context),
        "observation_config": asdict(context.obs_config),
        "policy_input_features": {
            "order": list(POLICY_INPUT_FEATURE_ORDER),
            "dimension": _policy_input_feature_dim(context),
        },
        "observation_transform": _observation_transform_state_from_trainer(
            checkpoint,
            context=context,
        ),
        "action_config": _action_config_from_context(context),
        "graph_contract": _graph_contract_from_context(context),
        "graph_name": _graph_name(context=context, checkpoint=checkpoint),
    }


def save_policy_bundle(
    checkpoint: str | Path | Mapping[str, Any],
    output_path: str | Path,
    *,
    env: object | None = None,
    experiment: str | Path | ExperimentConfig | None = None,
    device: torch.device | str | None = None,
) -> Path:
    """Write a native MLP inference bundle derived from a checkpoint."""
    checkpoint_dict = load_checkpoint(checkpoint)
    if is_policy_bundle(checkpoint_dict):
        bundle = checkpoint_dict
    else:
        resolved_device = resolve_device(device=device, env=env)
        context = resolve_bundle_context(
            env=env,
            experiment=experiment,
            device=resolved_device,
        )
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
        raise ValueError(
            "expected a native TorchRL Trainer checkpoint with a collector state."
        )
    policy_state = collector.get("policy_state_dict")
    if isinstance(policy_state, Mapping):
        return policy_state
    raise ValueError(
        "native TorchRL Trainer checkpoint does not contain an actor state. "
        "Expected collector.policy_state_dict."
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
    base_config = ObservationConfig(
        include_action_mask=context.obs_config.include_action_mask,
        inventory_scale=context.obs_config.inventory_scale,
        pipeline_scale=context.obs_config.pipeline_scale,
        lost_sales_scale=context.obs_config.lost_sales_scale,
        episode_length=context.obs_config.episode_length,
        mask_infinite_supplier_inventory=context.obs_config.mask_infinite_supplier_inventory,
    )
    graph = context.graph
    physical_dim = (
        2 * int(graph.num_nodes) * int(graph.num_skus)
        + int(graph.retailer_mask.sum().item()) * int(graph.num_skus)
        + 1
        + (int(graph.num_actions) if base_config.include_action_mask else 0)
    )
    return compute_obs_dim(graph, base_config) - physical_dim


def _action_config_from_context(context: PolicyBundleContext) -> dict[str, Any]:
    method = (
        context.action_method.value
        if isinstance(context.action_method, NonNegativityMethod)
        else str(context.action_method)
    )
    return {
        "method": method,
        "scale": context.action_scale,
        "round_to_int": context.action_round_to_int,
    }


def _action_values_from_bundle(
    bundle: Mapping[str, Any],
) -> tuple[NonNegativityMethod, float, bool]:
    raw_config = bundle.get("action_config")
    if isinstance(raw_config, Mapping):
        return (
            NonNegativityMethod(raw_config.get("method", NonNegativityMethod.SOFTPLUS)),
            float(raw_config.get("scale", 1.0)),
            bool(raw_config.get("round_to_int", False)),
        )
    raise ValueError("policy bundle is missing action_config.")


def _observation_config_from_bundle(bundle: Mapping[str, Any]) -> ObservationConfig:
    raw_config = bundle.get("observation_config")
    if isinstance(raw_config, Mapping):
        return ObservationConfig(**dict(raw_config))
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

    retailer_mask = _graph_tensor(contract, "retailer_mask", torch.bool, device)
    retailer_indices = _optional_graph_tensor(
        contract.get("retailer_indices"),
        torch.long,
        device,
    )
    if retailer_indices is None:
        retailer_indices = retailer_mask.nonzero(as_tuple=False).flatten()

    return SimpleNamespace(
        compiled_graph_id=contract.get("compiled_graph_id"),
        graph_name=contract.get("graph_name"),
        num_nodes=int(contract["num_nodes"]),
        num_edges=int(contract["num_edges"]),
        num_skus=int(contract["num_skus"]),
        num_actions=int(contract["num_actions"]),
        node_id_to_idx=dict(contract.get("node_id_to_idx", {})),
        edge_id_to_idx=dict(contract.get("edge_id_to_idx", {})),
        sku_id_to_idx=dict(contract.get("sku_id_to_idx", {})),
        node_idx_to_name=dict(contract.get("node_idx_to_name", {})),
        node_name_to_idx=dict(contract.get("node_name_to_idx", {})),
        retailer_mask=retailer_mask,
        supplier_mask=_graph_tensor(contract, "supplier_mask", torch.bool, device),
        retailer_indices=retailer_indices,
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
    experiment = context.experiment
    if experiment is None:
        return None
    return experiment.metadata.name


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
        if not (
            isinstance(mean, torch.Tensor)
            and isinstance(var, torch.Tensor)
            and isinstance(count, torch.Tensor)
        ):
            continue
        return mean, var, count, float(extra_state.get("eps", RUNNING_MEAN_STD_EPS))
    return None


def _observation_clip_bounds(
    context: PolicyBundleContext,
) -> tuple[torch.Tensor | None, torch.Tensor | None] | None:
    experiment = context.experiment
    if experiment is None:
        return None
    clip = experiment.training.training.observation_clip
    if clip is None:
        return None
    return torch.tensor(-float(clip)), torch.tensor(float(clip))


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _graph_tensor(
    mapping: Mapping[str, Any],
    key: str,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    value = mapping.get(key)
    tensor = _optional_graph_tensor(value, dtype, device)
    if tensor is None:
        raise ValueError(f"graph_contract is missing {key}.")
    return tensor


def _optional_graph_tensor(
    value: Any,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, dtype=dtype, device=device)


def _state_to_cpu(state: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _value_to_cpu(value) for key, value in state.items()}


def _value_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return _state_to_cpu(value)
    return value


__all__ = [
    "GRAPH_CONTRACT_SCHEMA_VERSION",
    "POLICY_BUNDLE_SCHEMA_VERSION",
    "POLICY_FAMILY",
    "PolicyBundleContext",
    "actor_state_from_bundle",
    "context_from_bundle",
    "context_from_env",
    "is_policy_bundle",
    "load_checkpoint",
    "model_config_from_bundle",
    "policy_bundle_from_checkpoint",
    "resolve_bundle_context",
    "resolve_device",
    "save_policy_bundle",
    "unwrap_ddp_state_dict",
    "validate_policy_bundle",
]
