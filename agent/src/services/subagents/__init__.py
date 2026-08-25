"""Subagent backend abstractions for Inventory Agent."""

from .backends import (
    ACPSubagentBackend,
    AIQSubagentBackend,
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
    build_subagent_backend,
    build_subagent_backends,
)
from .middleware import SubagentReadToolsMiddleware
from .models import (
    SubagentActivity,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
    SubagentPermissionOption,
)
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
    "SubagentPermissionError",
    "SubagentPermissionOption",
    "SubagentReadToolsMiddleware",
    "SubagentReconciliation",
    "SubagentReconciliationAction",
    "SubagentService",
    "SubagentServiceReconciler",
    "SubagentStatus",
    "SubagentThreadBusyError",
    "SubagentTurnResult",
    "build_subagent_backend",
    "build_subagent_backends",
]
