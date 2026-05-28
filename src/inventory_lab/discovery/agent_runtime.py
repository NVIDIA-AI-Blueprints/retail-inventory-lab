"""Runtime-neutral discovery agent workflow contracts.

Phase 1 exposes generic names while the only concrete executor remains the
legacy NAT adapter. This module intentionally imports no Deep Agents runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from inventory_lab.config.discovery import AgentRuntimeConfig, AgentWorkflowConfig

from .models import AgentTraceRecord


@dataclass(frozen=True)
class AgentWorkflowExecutionResult:
    """Validated result of one discovery agent workflow execution."""

    workflow_config_path: Path
    run_dir: Path
    output_artifact_ids: list[str]
    traces: list[AgentTraceRecord]
    trace_path: Path
    agent_runtime: str = "nat_legacy"


class AgentWorkflowExecutorProtocol(Protocol):
    """Duck-typed executor contract used by discovery orchestration callers."""

    def run(
        self,
        workflow_config_path: Path,
        *,
        run_dir: Path,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int] | None = None,
        workflow_input: dict[str, Any] | None = None,
    ) -> AgentWorkflowExecutionResult:
        """Execute a workflow and return validated artifacts and traces."""
        ...


def resolve_agent_workflow_config_path(
    agent_workflow_config: Path | str | None,
    legacy_nat_workflow_config: Path | str | None,
) -> Path | None:
    """Resolve generic and deprecated workflow-config arguments.

    The deprecated NAT flag is still accepted during Phase 1, but it must
    select the same legacy workflow path as the generic flag if both are set.
    """

    agent_path = Path(agent_workflow_config) if agent_workflow_config is not None else None
    nat_path = (
        Path(legacy_nat_workflow_config) if legacy_nat_workflow_config is not None else None
    )
    if agent_path is not None and nat_path is not None and agent_path != nat_path:
        raise ValueError(
            "--agent-workflow-config and deprecated --nat-workflow-config must point "
            "to the same legacy NAT workflow path during Phase 1 compatibility"
        )
    return agent_path or nat_path


__all__ = [
    "AgentRuntimeConfig",
    "AgentTraceRecord",
    "AgentWorkflowConfig",
    "AgentWorkflowExecutionResult",
    "AgentWorkflowExecutorProtocol",
    "resolve_agent_workflow_config_path",
]
