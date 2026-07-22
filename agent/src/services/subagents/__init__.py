"""Subagent backend abstractions for Inventory Agent."""

from .backends import (
    ACPSubagentBackend,
    AIQSubagentBackend,
    SubagentActivitySink,
    SubagentActivityUpdate,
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
from .middleware import (
    SubagentReadToolsMiddleware,
    SubagentToolsMiddleware,
    assistant_launch_metadata,
    build_subagent_system_prompt,
)
from .models import SubagentActivity, SubagentActivityKind, SubagentJob, SubagentJobStatus
from .reconciler import SubagentServiceReconciler
from .runner import SubagentJobRunner
from .service import SubagentDisabledError, SubagentService, SubagentThreadBusyError

__all__ = [
    "ACPSubagentBackend",
    "AIQSubagentBackend",
    "SubagentActivity",
    "SubagentActivityKind",
    "SubagentActivitySink",
    "SubagentActivityUpdate",
    "SubagentBackend",
    "SubagentDisabledError",
    "SubagentJob",
    "SubagentJobRunner",
    "SubagentJobStatus",
    "SubagentNotConnectedError",
    "SubagentOperationNotSupported",
    "SubagentReadToolsMiddleware",
    "SubagentReconciliation",
    "SubagentReconciliationAction",
    "SubagentService",
    "SubagentServiceReconciler",
    "SubagentStatus",
    "SubagentThreadBusyError",
    "SubagentToolsMiddleware",
    "SubagentTurnResult",
    "assistant_launch_metadata",
    "build_subagent_backend",
    "build_subagent_backends",
    "build_subagent_system_prompt",
]
