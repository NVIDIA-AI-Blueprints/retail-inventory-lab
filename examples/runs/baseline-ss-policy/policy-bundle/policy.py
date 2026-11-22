# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable entry point for Inventory Lab's native untuned (s, S) baseline."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from inventory_lab.config import BaselineSSPolicyConfig
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.policies import BaselineSSPolicy, build_policy
from torch import Tensor


class PortableBaseline:
    """Build the native policy on the evaluator's graph for each rollout group."""

    def __init__(self, config: BaselineSSPolicyConfig) -> None:
        self._config = config
        self._policy: BaselineSSPolicy | None = None

    def reset(self, context: Mapping[str, Any]) -> None:
        self._policy = build_policy(self._config, context["graph"])

    def act(self, observation: PolicyObservation) -> Tensor:
        if self._policy is None:
            raise RuntimeError("Reset the policy before requesting actions")
        return self._policy(observation)


def load_policy(bundle_dir: Path) -> PortableBaseline:
    """Load the frozen baseline configuration from the staged bundle."""
    config = BaselineSSPolicyConfig.model_validate_json((bundle_dir / "policy.json").read_bytes())
    return PortableBaseline(config)
