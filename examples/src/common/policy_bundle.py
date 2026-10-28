# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-family dispatch at portable bundle boundaries; MLP schema stays intact."""

from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

from .gated_mlp_policy import bundle as mlp
from .gated_mlp_policy.model import GatedActorCritic
from .gated_mlp_policy.policy import GatedPolicy as MLPPolicy


def family(model: GatedActorCritic) -> str:
    return getattr(model, "policy_family", mlp.POLICY_FAMILY)


def _implementation(
    source: str | Path | Mapping[str, Any],
) -> tuple[ModuleType, dict[str, Any]]:
    bundle = mlp._read_bundle(source)
    if bundle.get("policy_family") == "per_sku_gated_gnn":
        from gnn import bundle as graph

        return graph, bundle
    return mlp, bundle


def load_policy_bundle(
    source: str | Path | Mapping[str, Any], *, device: torch.device | str = "cpu"
) -> tuple[GatedActorCritic, dict[str, Any]]:
    implementation, bundle = _implementation(source)
    return implementation.load_policy_bundle(bundle, device=device)


def save_policy_bundle(
    model: GatedActorCritic, path: str | Path, metadata: dict[str, Any] | None = None
) -> None:
    if family(model) == "per_sku_gated_gnn":
        from gnn.bundle import save_policy_bundle as save_graph

        save_graph(model, path, metadata)
    else:
        mlp.save_policy_bundle(model, path, metadata)


def validate_policy_bundle_for_scenario(
    source: str | Path | Mapping[str, Any], *, scenario_components: Any
) -> None:
    implementation, bundle = _implementation(source)
    implementation.validate_policy_bundle_for_scenario(
        bundle, scenario_components=scenario_components
    )


class GatedPolicy(MLPPolicy):
    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path | Mapping[str, Any],
        *,
        device: torch.device | str = "cpu",
        stochastic: bool = False,
    ) -> "GatedPolicy":
        model, _ = load_policy_bundle(path, device=device)
        return cls(model, stochastic=stochastic)
