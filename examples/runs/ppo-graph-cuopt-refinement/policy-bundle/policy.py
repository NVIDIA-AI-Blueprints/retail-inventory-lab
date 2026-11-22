# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reload the retained PPO cohort controller through Inventory Lab's bundle API."""

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.rationing import proportional_rationing
from torch import Tensor

from .controller import RLPolicy, validate_checkpoint
from .information import BusinessState


class PortableCohortPolicy:
    """Keep daily receipt estimates within one physical rollout group."""

    def __init__(self, checkpoint: Path) -> None:
        """Read and validate the frozen configuration before the first reset."""
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        validate_checkpoint(state)
        self._parameters = state["config"]["parameters"]
        self._checkpoint = checkpoint
        self._policy: RLPolicy | None = None
        self._previous_shipments: Tensor | None = None
        self._day: Tensor | None = None

    def reset(self, context: Mapping[str, object]) -> None:
        """Build a fresh controller on the evaluator device for this rollout group."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("The cohort policy requires a compiled Inventory Lab graph")
        self._policy = RLPolicy(graph, self._parameters, self._checkpoint)
        self._previous_shipments = None
        self._day = torch.zeros(
            int(context["num_envs"]), device=graph.device, dtype=torch.long
        )

    def act(self, observation: PolicyObservation) -> Tensor:
        """Return flat shipment requests and retain their projected acceptance."""
        if self._policy is None or self._day is None:
            raise RuntimeError("Reset the cohort policy before requesting actions")
        state = BusinessState(
            SimpleNamespace(
                inventory=observation.inventory,
                pipeline=observation.pipeline,
                policy_inputs=observation.policy_inputs,
                realized_shipments=(
                    torch.zeros_like(observation.pipeline[..., 0])
                    if self._previous_shipments is None
                    else self._previous_shipments
                ),
            )
        )
        actions = self._policy(state)

        # The refill allocator already limits requests to observed on-hand stock.
        # Native rationing also applies supplier, edge, and shared-pool limits.
        self._previous_shipments = proportional_rationing(
            actions, observation.inventory, self._policy.graph, time_step=self._day
        )
        self._day.add_(1)
        return actions


def load_policy(bundle_dir: Path) -> PortableCohortPolicy:
    """Load the selected checkpoint from the verified bundle snapshot."""
    return PortableCohortPolicy(bundle_dir / "assets" / "selected.pt")
