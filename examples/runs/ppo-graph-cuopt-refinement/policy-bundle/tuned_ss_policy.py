# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Threshold-only child of the native dynamic BaselineSSPolicy."""

import math

import torch
from inventory_lab.policies.baseline_ss import BaselineSSPolicy


class TunedSSPolicy(BaselineSSPolicy):
    """Native thresholds scaled by six echelon/economic-class parameter pairs."""

    def __init__(self, graph, parameters):
        """Initialize the selected policy tensors and static graph mappings."""
        super().__init__(graph)
        if set(parameters) != {"delta", "beta"}:
            raise ValueError("Exactly delta and beta arrays required")
        delta, beta = parameters["delta"], parameters["beta"]
        if len(delta) != 6 or len(beta) != 6:
            raise ValueError("Six parameters per type required")
        if not all(math.isfinite(x) and -1 <= x <= 2 for x in delta):
            raise ValueError("delta outside [-1,2]")
        if not all(math.isfinite(x) and 0.25 <= x <= 4 for x in beta):
            raise ValueError("beta outside [.25,4]")
        self.parameters = {"delta": list(delta), "beta": list(beta)}
        ids = torch.tensor(
            [sid for sid, _ in sorted(graph.sku_id_to_idx.items(), key=lambda x: x[1])],
            device=graph.device,
        )
        mod = ids[self.active_sku_idx] % 10
        cls = torch.where(
            (mod == 1) | (mod == 0), 0, torch.where((mod == 2) | (mod == 9), 2, 1)
        )
        echelon = torch.tensor(
            [
                0
                if graph.node_idx_to_name[n].startswith("dc_")
                else 1
                if graph.node_idx_to_name[n].startswith("retailer_")
                else -10
                for n in range(graph.num_nodes)
            ],
            device=graph.device,
        )
        self.group_index = 3 * echelon[self.active_node_idx] + cls
        if not bool(((self.group_index >= 0) & (self.group_index < 6)).all()):
            raise ValueError("Unknown destination echelon")
        self.delta = torch.tensor(delta, dtype=torch.float32, device=graph.device)[
            self.group_index
        ]
        self.beta = torch.tensor(beta, dtype=torch.float32, device=graph.device)[
            self.group_index
        ]

    def compute_reorder_levels(self, state):
        """Apply the recorded offsets and lot multipliers with native ceiling rules."""
        q0, alpha, Q0, s0, S0 = super().compute_reorder_levels(state)
        Q = torch.ceil(self.beta * Q0)
        s = torch.ceil(s0 + self.delta * Q0)
        # Native zero-demand lines have Q0=s0=0; these formulas preserve them.
        return q0, alpha, Q, s, s + Q
