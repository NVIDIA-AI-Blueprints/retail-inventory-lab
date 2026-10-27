# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative configuration-to-policy construction."""

from pathlib import Path

import torch

from inventory_lab._device import resolve_execution_device
from inventory_lab.config.policy import BaselineSSPolicyConfig, LocalPythonPolicyConfig
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.policies.baseline_ss import BaselineSSPolicy
from inventory_lab.policies.local_python import (
    PolicyBuildContext,
    build_local_python_policy,
)
from inventory_lab.sim.rollout import Policy


def build_policy(
    config: BaselineSSPolicyConfig,
    graph: CompiledGraph,
) -> BaselineSSPolicy:
    """Build the configured heuristic policy."""
    if not isinstance(config, BaselineSSPolicyConfig):
        raise TypeError(
            "policy config must be BaselineSSPolicyConfig, "
            f"got {type(config).__name__}"
        )
    return BaselineSSPolicy(graph)


def build_evaluation_policy(
    config: BaselineSSPolicyConfig | LocalPythonPolicyConfig,
    graph: CompiledGraph,
    *,
    scenario_digest: str,
    device: torch.device | str,
    policy_root: str | Path | None = None,
) -> Policy:
    """Build a maintained or trusted-local evaluation policy."""
    resolved_device = resolve_execution_device(device)
    if graph.device != resolved_device:
        raise ValueError("policy graph must be on the selected device")
    if isinstance(config, BaselineSSPolicyConfig):
        return build_policy(config, graph)
    if isinstance(config, LocalPythonPolicyConfig):
        if policy_root is None:
            raise ValueError("policy_root is required for a local Python policy")
        return build_local_python_policy(
            config,
            context=PolicyBuildContext(
                graph=graph,
                scenario_digest=scenario_digest,
                device=resolved_device,
            ),
            policy_root=policy_root,
        )
    raise TypeError(
        "policy config must be BaselineSSPolicyConfig or LocalPythonPolicyConfig, "
        f"got {type(config).__name__}"
    )


__all__ = ["build_evaluation_policy", "build_policy"]
