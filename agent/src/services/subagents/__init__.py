"""Subagent backend abstractions for Inventory Agent."""

from .backends import (
    ACPSubagentBackend,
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
from .models import (
    SubagentActivity,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
    SubagentPermissionOption,
)
from .reconciler import SubagentServiceReconciler
from .runner import SubagentJobRunner
from .service import SubagentService, SubagentThreadBusyError

__all__ = [
    "ACPSubagentBackend",
    "SubagentActivity",
    "SubagentActivityKind",
    "SubagentActivitySink",
    "SubagentActivityUpdate",
    "SubagentBackend",
    "SubagentJob",
    "SubagentJobRunner",
    "SubagentJobStatus",
    "SubagentNotConnectedError",
    "SubagentOperationNotSupported",
    "SubagentPermissionError",
    "SubagentPermissionOption",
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
