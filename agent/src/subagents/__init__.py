"""Subagent backend abstractions for Inventory Lab Assistant."""

from .backends import (
    ACPSubagentBackend,
    AIQSubagentBackend,
    SubagentBackend,
    SubagentNotConnectedError,
    SubagentOperationNotSupported,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentStatus,
    SubagentTurnResult,
    build_subagent_backend,
    build_subagent_backends,
)
from .middleware import SubagentMiddleware, assistant_launch_metadata, build_subagent_system_prompt
from .models import SubagentJob, SubagentJobStatus
from .reconciler import SubagentServiceReconciler
from .registry import SubagentRegistry
from .runner import SubagentJobRunner
from .service import SubagentService, SubagentThreadBusyError

__all__ = [
    "ACPSubagentBackend",
    "AIQSubagentBackend",
    "SubagentBackend",
    "SubagentJob",
    "SubagentJobRunner",
    "SubagentJobStatus",
    "SubagentMiddleware",
    "SubagentNotConnectedError",
    "SubagentOperationNotSupported",
    "SubagentReconciliation",
    "SubagentReconciliationAction",
    "SubagentRegistry",
    "SubagentService",
    "SubagentServiceReconciler",
    "SubagentStatus",
    "SubagentThreadBusyError",
    "SubagentTurnResult",
    "assistant_launch_metadata",
    "build_subagent_backend",
    "build_subagent_backends",
    "build_subagent_system_prompt",
]
