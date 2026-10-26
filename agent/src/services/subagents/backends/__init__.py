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
    SubagentNotConnectedError,
    SubagentOperationNotSupported,
    SubagentPermissionError,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentStatus,
    SubagentTurnResult,
)


def build_subagent_backend(name: str, config: SubagentConfig, description: str) -> SubagentBackend:
    """Create a backend object for one configured subagent."""
    backend = ACPSubagentBackend(name=name, config=config, description=description)
    if name == "developer" and config.type == "codex":
        # Codex requires a transport even for a disabled server when no project entry exists.
        backend.env_overrides["CODEX_CONFIG"] = (
            '{"mcp_servers.arena": {"url": "http://127.0.0.1:57341/mcp", "enabled": false}}'
        )
    elif name == "developer" and config.type == "claude-code":
        backend.session_meta = {"claudeCode": {"options": {"strictMcpConfig": True}}}
    return backend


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
    "SubagentNotConnectedError",
    "SubagentOperationNotSupported",
    "SubagentPermissionError",
    "SubagentReconciliation",
    "SubagentReconciliationAction",
    "SubagentStatus",
    "SubagentTurnResult",
    "build_subagent_backend",
    "build_subagent_backends",
]
