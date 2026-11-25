# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent backend abstractions for Inventory Agent."""

from .backends import (
    ACPSubagentBackend,
    EvaluationProcessBackend,
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentBackend,
    SubagentMcpServer,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
    build_subagent_backend,
    build_subagent_backends,
)
from .errors import (
    SubagentNotConnectedError,
    SubagentOperationNotSupported,
    SubagentPermissionError,
    SubagentThreadBusyError,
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
from .service import ARENA_TOKEN_HEADER, SubagentService

__all__ = [
    "ARENA_TOKEN_HEADER",
    "ACPSubagentBackend",
    "EvaluationProcessBackend",
    "SubagentActivity",
    "SubagentActivityKind",
    "SubagentActivitySink",
    "SubagentActivityUpdate",
    "SubagentBackend",
    "SubagentJob",
    "SubagentJobRunner",
    "SubagentJobStatus",
    "SubagentMcpServer",
    "SubagentNotConnectedError",
    "SubagentOperationNotSupported",
    "SubagentPermissionError",
    "SubagentPermissionOption",
    "SubagentReconciliation",
    "SubagentReconciliationAction",
    "SubagentService",
    "SubagentServiceReconciler",
    "SubagentSessionContext",
    "SubagentStatus",
    "SubagentThreadBusyError",
    "SubagentTurnResult",
    "build_subagent_backend",
    "build_subagent_backends",
]
