# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native simulator policy callback for a relocated gated policy bundle."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from .bundle import load_policy_bundle
from .model import GatedActorCritic


class GatedPolicy:
    def __init__(self, model: GatedActorCritic, *, stochastic: bool = False) -> None:
        self.model = model.eval()
        self.stochastic = stochastic

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path | Mapping[str, Any],
        *,
        device: torch.device | str = "cpu",
        stochastic: bool = False,
    ) -> GatedPolicy:
        model, _metadata = load_policy_bundle(path, device=device)
        return cls(model, stochastic=stochastic)

    @torch.no_grad()
    def __call__(self, state: Any) -> torch.Tensor:
        features = self.model.features_from_state(state)
        return self.model.sample(features, deterministic=not self.stochastic)["action"]
