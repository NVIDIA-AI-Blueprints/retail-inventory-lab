# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict, portable GNN bundles; runtime graph handles are reconstructed."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from common.gated_mlp_policy import bundle as mlp_bundle
from common.gated_mlp_policy.features import (
    FEATURE_BLOCKS,
    check_graph_contract,
    graph_from_contract,
)

from .config import GraphModelConfig
from .model import (
    GRAPH_FEATURE_SCHEMA,
    SEMANTIC_FEATURE_SCHEMA,
    SHARED_FEATURE_SCHEMA,
    GatedGraphActorCritic,
    semantic_feature_statistics,
    shared_feature_statistics,
)

POLICY_FAMILY = "per_sku_gated_gnn"
SCHEMA_VERSION = 4


def validate_policy_bundle(bundle: Mapping[str, Any]) -> None:
    """Reject incompatible schemas, graph buffers, normalization and tensor states."""
    required = {
        "schema_version",
        "policy_family",
        "feature_blocks",
        "graph_contract",
        "model_config",
        "state_dict",
        "metadata",
        "graph_feature_schema",
        "backend_metadata",
    }
    if (
        set(bundle) != required
        or type(bundle["schema_version"]) is not int
        or bundle["schema_version"] not in (1, 2, 3, SCHEMA_VERSION)
        or bundle["policy_family"] != POLICY_FAMILY
    ):
        raise ValueError("Unsupported GNN bundle fields/family/schema")
    config = bundle["model_config"]
    GraphModelConfig.model_validate(config)
    model_fields = {
        "hidden_sizes",
        "quantity_std",
        "exploration_floor",
        "bound_multiplier",
        "quantity_scale",
        "backend",
    }
    if bundle["schema_version"] >= 2:
        model_fields.add("actor_normalization")
    if bundle["schema_version"] >= 4:
        model_fields.add("message_aggregation")
    if set(config) != model_fields:
        raise ValueError("Invalid GNN model configuration fields")
    normalization = config.get("actor_normalization", "position")
    if normalization == "semantic_v2" and bundle["schema_version"] < 3:
        raise ValueError("Semantic v2 normalization requires bundle schema 3")
    feature_schema = {
        "position": GRAPH_FEATURE_SCHEMA,
        "feature_type": SHARED_FEATURE_SCHEMA,
        "semantic_v2": SEMANTIC_FEATURE_SCHEMA,
    }[normalization]
    if bundle["graph_feature_schema"] != feature_schema:
        raise ValueError("GNN feature schema mismatch")
    if config["backend"] not in ("pyg", "reference"):
        raise ValueError("Unsupported GNN backend")
    backend_metadata = bundle["backend_metadata"]
    if set(backend_metadata) != {
        "torch",
        "torch_geometric",
        "convolution_acceleration",
        "runtime_handles",
    } or not all(
        isinstance(value, str) and value for value in backend_metadata.values()
    ):
        raise ValueError("Invalid GNN backend metadata")
    if backend_metadata["convolution_acceleration"] != "none":
        raise ValueError("This GNN implementation does not provide cuGraph convolution")
    # Reuse the parent's feature, prior, eligibility and finite-tensor invariants.
    parent = {
        name: bundle[name]
        for name in required - {"graph_feature_schema", "backend_metadata"}
    }
    parent["policy_family"] = mlp_bundle.POLICY_FAMILY
    parent["schema_version"] = mlp_bundle.SCHEMA_VERSION
    mlp_bundle.validate_policy_bundle(parent)
    state = bundle["state_dict"]
    graph = graph_from_contract(bundle["graph_contract"], "cpu")
    # fork_rng makes validation/reconstruction transparent to training random streams.
    with torch.random.fork_rng(devices=[]):
        model = GatedGraphActorCritic(
            graph,
            **config,
            bounds=state["bounds"],
            prior_quantity=state["prior_quantity"],
            supported_mask=state["supported_mask"],
        )
    for name, expected_value in model.state_dict().items():
        value = state.get(name)
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != expected_value.dtype
            or value.shape != expected_value.shape
        ):
            raise ValueError(f"GNN state shape/dtype mismatch: {name}")
    for name, value in model.named_buffers():
        if name.startswith("actor.") and not torch.equal(value, state.get(name)):
            raise ValueError(f"GNN graph buffer differs from graph contract: {name}")
    if normalization == "feature_type":
        expected = shared_feature_statistics(
            state["encoder.feature_mean"],
            state["encoder.feature_std"],
            model.actor.view.block_sizes,
        )
        for name, value in zip(("actor_feature_mean", "actor_feature_std"), expected):
            if not torch.allclose(state[name], value, rtol=1e-6, atol=1e-7):
                raise ValueError(f"GNN actor normalization is inconsistent: {name}")
    elif normalization == "semantic_v2":
        variance = state["actor_feature_population_variance"]
        if not bool((variance >= 0).all()):
            raise ValueError("GNN population variance must be nonnegative")
        expected = semantic_feature_statistics(
            state["encoder.feature_mean"], variance, model.actor.view.block_sizes
        )
        expected_std = variance.sqrt()
        expected_std = torch.where(
            expected_std > 1e-8, expected_std, torch.ones_like(expected_std)
        )
        if not torch.allclose(
            state["encoder.feature_std"], expected_std, rtol=1e-5, atol=1e-7
        ):
            raise ValueError(
                "GNN population variance differs from critic normalization"
            )
        for name, value in zip(("actor_feature_mean", "actor_feature_std"), expected):
            if not torch.allclose(state[name], value, rtol=1e-6, atol=1e-7):
                raise ValueError(f"GNN actor normalization is inconsistent: {name}")
    model.load_state_dict(state, strict=True)


def save_policy_bundle(
    model: GatedGraphActorCritic,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Validate and atomically save CPU tensors with a versioned portable contract."""
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "policy_family": POLICY_FAMILY,
        "feature_blocks": list(FEATURE_BLOCKS),
        "graph_feature_schema": {
            "position": GRAPH_FEATURE_SCHEMA,
            "feature_type": SHARED_FEATURE_SCHEMA,
            "semantic_v2": SEMANTIC_FEATURE_SCHEMA,
        }[model.actor_normalization],
        "graph_contract": model.graph_contract,
        "model_config": {
            "hidden_sizes": list(model.graph_hidden_sizes),
            "quantity_std": model.quantity_std,
            "exploration_floor": model.exploration_floor,
            "bound_multiplier": model.bound_multiplier,
            "quantity_scale": model.encoder.quantity_scale,
            "backend": model.actor.backend,
            "actor_normalization": model.actor_normalization,
            "message_aggregation": model.actor.message_aggregation,
        },
        "backend_metadata": {
            "torch": str(torch.__version__),
            "torch_geometric": importlib.metadata.version("torch-geometric"),
            "convolution_acceleration": "none",
            "runtime_handles": "reconstructed from graph tensors",
        },
        "state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
        "metadata": dict(metadata or {}),
    }
    validate_policy_bundle(bundle)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(bundle, temporary)
    temporary.replace(path)


def load_policy_bundle(
    source: str | Path | Mapping[str, Any], *, device: torch.device | str = "cpu"
) -> tuple[GatedGraphActorCritic, dict[str, Any]]:
    """Validate and reconstruct a policy without consuming caller random streams."""
    bundle = mlp_bundle._read_bundle(source)
    validate_policy_bundle(bundle)
    state = bundle["state_dict"]
    config = dict(bundle["model_config"])
    if torch.device(device).type == "cpu":
        config["backend"] = "reference"
    # Build on CPU and move once; do not consume CUDA RNG while reconstructing.
    with torch.random.fork_rng(devices=[]):
        model = GatedGraphActorCritic(
            graph_from_contract(bundle["graph_contract"], "cpu"),
            **config,
            bounds=state["bounds"],
            prior_quantity=state["prior_quantity"],
            supported_mask=state["supported_mask"],
        )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), dict(bundle["metadata"])


def validate_policy_bundle_for_scenario(
    source: str | Path | Mapping[str, Any], *, scenario_components: Any
) -> None:
    """Require the exact native graph contract and scenario execution digest."""
    from inventory_lab.config import scenario_components_digest

    bundle = mlp_bundle._read_bundle(source)
    validate_policy_bundle(bundle)
    check_graph_contract(bundle["graph_contract"], scenario_components.graph)
    if bundle["metadata"].get("scenario_digest") != scenario_components_digest(
        scenario_components
    ):
        raise ValueError("GNN bundle scenario contents differ from evaluation scenario")
