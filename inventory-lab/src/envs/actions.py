# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Action decoding for RL policies.

Maps raw neural network outputs to valid simulator actions.

The NN outputs a continuous vector of shape (B, |F|) where |F| is the number
of eligible (edge, SKU) pairs. This module applies non-negativity enforcement,
optional scaling, and optional integer rounding. Rationing and clipping to
inventory availability happen inside the transition kernel — this module does
NOT enforce those constraints.

Integer rounding (``round_to_int=True``) projects actions to the nearest
integer via ``torch.round``, matching the integer projection applied to demand
(equation D in ``docs/lab/math_appendix.md``) and lead times. The output remains
float32 so downstream tensor ops are unaffected.

Design rules (from skills/inventory-policy-development/references/policy-design.md):
- Action space maps directly to replenishment/shipment control variables
- Clipping and feasibility enforcement must be explicit
- Action postprocessing must not silently rewrite policy intent
"""

from __future__ import annotations

import torch
from torch import Tensor

from inventory_lab.config.policy import ActionConfig
from inventory_lab.graph.types import CompiledGraph


def decode_actions(
    raw_actions: Tensor,
    graph: CompiledGraph,
    config: ActionConfig,
) -> Tensor:
    """Decode raw NN outputs into non-negative simulator actions.

    Parameters
    ----------
    raw_actions:
        Raw policy outputs, shape (B, |F|), float32, on device.
    graph:
        Compiled graph (used for validation only; action_edge/action_sku
        define the mapping but are consumed by the transition kernel).
    config:
        Validated decoding contract. If ``round_to_int`` is true, actions are
        rounded to the nearest integer after non-negativity
        enforcement and scaling.  Replenishment quantities are inherently
        integral; this mirrors the integer projection applied to demand
        (equation D) and lead times (equation L).  The result stays float32.

    Returns
    -------
    Tensor
        Non-negative actions, shape (B, |F|), float32, same device.

    Raises
    ------
    ValueError
        If raw_actions has wrong shape.
    RuntimeError
        If raw or decoded actions contain nonfinite values. CUDA assertions
        are asynchronous and surface at a subsequent synchronization.
    """
    F = graph.num_actions
    if raw_actions.ndim != 2 or raw_actions.shape[1] != F:
        raise ValueError(f"Expected raw_actions shape (B, {F}), got {tuple(raw_actions.shape)}")
    torch._assert_async(
        torch.isfinite(raw_actions).all(),
        "raw_actions must contain only finite values",
    )

    if config.method == "clamp":
        actions = raw_actions.clamp(min=0.0)
    elif config.method == "softplus":
        actions = torch.nn.functional.softplus(raw_actions)
    elif config.method == "relu":
        actions = torch.relu(raw_actions)
    else:
        raise AssertionError(f"unreachable action method: {config.method}")

    if config.scale != 1.0:
        actions = actions * config.scale

    if config.round_to_int:
        actions = actions.round()

    torch._assert_async(
        torch.isfinite(actions).all(),
        "decoded actions must contain only finite values",
    )
    return actions


__all__ = ["decode_actions"]
