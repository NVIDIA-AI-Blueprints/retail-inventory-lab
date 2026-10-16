# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small state-aware local policy for the standalone evaluation example."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from inventory_lab.policies import PolicyBuildContext
from inventory_lab.sim import SimState


def build_policy(
    context: PolicyBuildContext,
    parameters: dict[str, Any],
    assets: Mapping[str, Path],
):
    """Build a threshold policy for one asset-selected destination and SKU."""
    selection = json.loads(assets["selection"].read_text(encoding="utf-8"))
    node_idx = context.graph.node_name_to_idx[selection["destination_node"]]
    sku_idx = context.graph.sku_id_to_idx[int(selection["sku_id"])]
    action_mask = (context.graph.edge_dst[context.graph.action_edge] == node_idx) & (
        context.graph.action_sku == sku_idx
    )
    reorder_point = float(parameters["reorder_point"])
    request_quantity = float(parameters["request_quantity"])

    def policy(state: SimState) -> torch.Tensor:
        below_threshold = state.inventory[:, node_idx, sku_idx] <= reorder_point
        return (
            below_threshold.to(dtype=torch.float32).unsqueeze(1)
            * action_mask.to(dtype=torch.float32).unsqueeze(0)
            * request_quantity
        )

    return policy
