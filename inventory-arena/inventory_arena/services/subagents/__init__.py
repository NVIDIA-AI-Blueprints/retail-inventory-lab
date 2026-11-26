# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent backend abstractions for Inventory Agent."""

from .backends import (
    ACPSubagentBackend,
    EvaluationProcessBackend,
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentMcpServer,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
    build_subagent_backend,
    build_subagent_backends,
)
from .errors import (
    SubagentNotConnectedError,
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
from .service import SubagentService
from .sessions import ARENA_TOKEN_HEADER

__all__ = [
    "ARENA_TOKEN_HEADER",
    "ACPSubagentBackend",
    "EvaluationProcessBackend",
    "SubagentActivity",
    "SubagentActivityKind",
    "SubagentActivitySink",
    "SubagentActivityUpdate",
    "SubagentJob",
    "SubagentJobStatus",
    "SubagentMcpServer",
    "SubagentNotConnectedError",
    "SubagentPermissionError",
    "SubagentPermissionOption",
    "SubagentReconciliationAction",
    "SubagentService",
    "SubagentSessionContext",
    "SubagentStatus",
    "SubagentThreadBusyError",
    "SubagentTurnResult",
    "build_subagent_backend",
    "build_subagent_backends",
]
