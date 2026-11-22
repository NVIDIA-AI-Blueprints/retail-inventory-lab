# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy information boundary: business inputs only, no episode metadata."""


class BusinessState:
    """Execute the selected experiment operation."""

    __slots__ = (
        "inventory",
        "pipeline",
        "realized_shipments",
        "policy_inputs",
        "_policy_inputs_origin",
        "_policy_inputs_origin_snapshot",
        "_policy_inputs_configured_source",
    )

    def __init__(self, state):
        """Initialize the selected policy tensors and static graph mappings."""
        self.inventory = state.inventory
        self.realized_shipments = state.realized_shipments
        self.pipeline = state.pipeline.sum(-1, keepdim=True)
        self.policy_inputs = state.policy_inputs
        self._policy_inputs_origin = None
        self._policy_inputs_origin_snapshot = None
        self._policy_inputs_configured_source = None

    def __getattr__(self, key):
        """Reject access to fields outside the causal business observation boundary."""
        raise AttributeError(f"Forbidden/unavailable policy field: {key}")


def business_view(state):
    """Expose aggregate pipeline and business inputs, excluding episode metadata."""
    return state if isinstance(state, BusinessState) else BusinessState(state)
