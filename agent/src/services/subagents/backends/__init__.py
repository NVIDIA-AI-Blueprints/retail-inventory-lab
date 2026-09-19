"""Backend implementations for configured subagents."""

from __future__ import annotations

from ....config import AIQSubagentConfig, SubagentConfig
from .acp import ACPSubagentBackend
from .aiq import AIQSubagentBackend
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
    if isinstance(config, AIQSubagentConfig):
        return AIQSubagentBackend(name=name, config=config, description=description)
    return ACPSubagentBackend(name=name, config=config, description=description)


def build_subagent_backends(
    configs: dict[str, SubagentConfig],
    descriptions: dict[str, str],
) -> dict[str, SubagentBackend]:
    """Create backend objects for configured subagents."""
    return {name: build_subagent_backend(name, config, descriptions[name]) for name, config in configs.items()}


__all__ = [
    "ACPSubagentBackend",
    "AIQSubagentBackend",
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
