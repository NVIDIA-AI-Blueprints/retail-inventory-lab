# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend implementations for configured subagents."""

from __future__ import annotations

from ....config import EvaluationConfig, SubagentConfig
from .acp import ACPSubagentBackend
from .evaluation import EvaluationProcessBackend
from .protocol import (
    SteeringResult,
    SteeringStatus,
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentBackend,
    SubagentMcpServer,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
)


def build_subagent_backend(name: str, config: SubagentConfig, description: str) -> SubagentBackend:
    """Create the backend that a subagent's configuration type selects."""
    if isinstance(config, EvaluationConfig):
        return EvaluationProcessBackend(name=name, config=config, description=description)
    return ACPSubagentBackend(name=name, config=config, description=description)


def build_subagent_backends(
    configs: dict[str, SubagentConfig],
    descriptions: dict[str, str],
) -> dict[str, SubagentBackend]:
    """Create backend objects for configured subagents."""
    return {name: build_subagent_backend(name, config, descriptions[name]) for name, config in configs.items()}


__all__ = [
    "ACPSubagentBackend",
    "EvaluationProcessBackend",
    "SteeringResult",
    "SteeringStatus",
    "SubagentActivitySink",
    "SubagentActivityUpdate",
    "SubagentBackend",
    "SubagentMcpServer",
    "SubagentReconciliation",
    "SubagentReconciliationAction",
    "SubagentSessionContext",
    "SubagentStatus",
    "SubagentTurnResult",
    "build_subagent_backend",
    "build_subagent_backends",
]
