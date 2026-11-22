# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable Inventory Lab entry point for the frozen threshold policy."""

import json
from collections.abc import Mapping
from pathlib import Path

from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from torch import Tensor

from .tuned_ss_policy import TunedSSPolicy


class PortableTunedSS:
    """Bind the selected thresholds to each rollout group's public graph."""

    def __init__(self, parameters: dict[str, list[float]]) -> None:
        """Retain the graph-independent parameters until evaluator reset."""
        self._parameters = parameters
        self._policy: TunedSSPolicy | None = None

    def reset(self, context: Mapping[str, object]) -> None:
        """Construct the policy on the evaluator's graph and device."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Tuned (s, S) requires an Inventory Lab compiled graph")
        self._policy = TunedSSPolicy(graph, self._parameters)

    def act(self, observation: PolicyObservation) -> Tensor:
        """Return dense primary-edge replenishment requests."""
        if self._policy is None:
            raise RuntimeError("Reset the policy before requesting actions")
        return self._policy(observation)


def load_policy(bundle_dir: Path) -> PortableTunedSS:
    """Load the frozen threshold vector from the staged inference assets."""
    data = json.loads((bundle_dir / "policy.json").read_text(encoding="utf-8"))
    return PortableTunedSS(data["parameters"])
