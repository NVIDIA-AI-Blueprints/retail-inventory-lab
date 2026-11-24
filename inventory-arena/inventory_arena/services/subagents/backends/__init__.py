# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend implementations for configured subagents."""

from __future__ import annotations

from ....config import SubagentConfig
from .acp import ACPSubagentBackend
from .protocol import (
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentBackend,
    SubagentMcpServer,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentSteeringCapability,
    SubagentSteeringOutcome,
    SubagentSteeringResult,
    SubagentTurnResult,
)


def build_subagent_backend(name: str, config: SubagentConfig, description: str) -> SubagentBackend:
    """Create a backend object for one configured subagent."""
    return ACPSubagentBackend(name=name, config=config, description=description)


def build_subagent_backends(
    configs: dict[str, SubagentConfig],
    descriptions: dict[str, str],
) -> dict[str, SubagentBackend]:
    """Create backend objects for configured subagents."""
    return {name: build_subagent_backend(name, config, descriptions[name]) for name, config in configs.items()}


__all__ = [
    "ACPSubagentBackend",
    "SubagentActivitySink",
    "SubagentActivityUpdate",
    "SubagentBackend",
    "SubagentMcpServer",
    "SubagentReconciliation",
    "SubagentReconciliationAction",
    "SubagentSessionContext",
    "SubagentStatus",
    "SubagentSteeringCapability",
    "SubagentSteeringOutcome",
    "SubagentSteeringResult",
    "SubagentTurnResult",
    "build_subagent_backend",
    "build_subagent_backends",
]
