# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained bundles for the experiment's gated policy family."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from .features import (
    FEATURE_BLOCKS,
    SKUFeatures,
    check_graph_contract,
    graph_from_contract,
)
from .model import GatedActorCritic

POLICY_FAMILY = "per_sku_gated_mlp"
SCHEMA_VERSION = 1


def _read_bundle(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    bundle = (
        dict(source)
        if isinstance(source, Mapping)
        else torch.load(source, map_location="cpu", weights_only=True)
    )
    if not isinstance(bundle, dict):
        raise ValueError("policy bundle must be a mapping")
    return bundle


def validate_policy_bundle(bundle: Mapping[str, Any]) -> None:
    required = {
        "schema_version",
        "policy_family",
        "feature_blocks",
        "graph_contract",
        "model_config",
        "state_dict",
        "metadata",
    }
    if set(bundle) != required:
        raise ValueError("invalid gated policy bundle fields")
    if (
        bundle["schema_version"] != SCHEMA_VERSION
        or bundle["policy_family"] != POLICY_FAMILY
    ):
        raise ValueError("unsupported gated policy bundle family/schema")
    if tuple(bundle["feature_blocks"]) != FEATURE_BLOCKS:
        raise ValueError("gated policy feature order mismatch")
    if not isinstance(bundle["metadata"], dict):
        raise ValueError("bundle metadata must be a dictionary")
    for name, value in bundle["state_dict"].items():
        if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"nonfinite or invalid bundle tensor: {name}")
    graph = graph_from_contract(bundle["graph_contract"], "cpu")
    state = bundle["state_dict"]
    if not torch.equal(state["eligible_mask"].cpu(), graph.edge_sku_mask.T):
        raise ValueError("bundle eligibility differs from its graph")
    if bool((state["supported_mask"] & ~state["eligible_mask"]).any()):
        raise ValueError("teacher support contains ineligible routes")
    if not torch.allclose(
        state["prior_logits"], torch.logit(state["prior_quantity"] / state["bounds"])
    ):
        raise ValueError("bundle quantity prior is internally inconsistent")
    if not bool((state["encoder.feature_std"] > 0).all()):
        raise ValueError("bundle normalization standard deviations must be positive")
    for name in ("edge_dst", "supplier_mask", "action_edge", "action_sku"):
        if not torch.equal(state[f"encoder.{name}"].cpu(), getattr(graph, name)):
            raise ValueError(f"bundle encoder graph mismatch: {name}")
    if not torch.equal(
        state["encoder.route_metadata"].cpu(), SKUFeatures(graph).route_metadata
    ):
        raise ValueError("bundle route features differ from its graph")


def validate_policy_bundle_for_scenario(
    source: str | Path | Mapping[str, Any], *, scenario_components: Any
) -> None:
    bundle = _read_bundle(source)
    validate_policy_bundle(bundle)
    check_graph_contract(bundle["graph_contract"], scenario_components.graph)
    from inventory_lab.config import scenario_components_digest

    if bundle["metadata"].get("scenario_digest") != scenario_components_digest(
        scenario_components
    ):
        raise ValueError("bundle scenario contents differ from evaluation scenario")


def save_policy_bundle(
    model: GatedActorCritic, path: str | Path, metadata: dict[str, Any] | None = None
) -> None:
    """Persist architecture, graph, preprocessing and learned weights atomically."""
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "policy_family": POLICY_FAMILY,
        "feature_blocks": list(FEATURE_BLOCKS),
        "graph_contract": model.graph_contract,
        "model_config": {
            "hidden_sizes": list(model.hidden_sizes),
            "quantity_std": model.quantity_std,
            "exploration_floor": model.exploration_floor,
            "bound_multiplier": model.bound_multiplier,
            "quantity_scale": model.encoder.quantity_scale,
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
) -> tuple[GatedActorCritic, dict[str, Any]]:
    """Load without a training environment, teacher object or source checkout."""
    bundle = _read_bundle(source)
    validate_policy_bundle(bundle)
    state = bundle["state_dict"]
    model = GatedActorCritic(
        graph_from_contract(bundle["graph_contract"], device),
        **bundle["model_config"],
        bounds=state["bounds"].to(device),
        prior_quantity=state["prior_quantity"].to(device),
        supported_mask=state["supported_mask"].to(device),
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, dict(bundle["metadata"])
