# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent backend abstractions for Inventory Agent."""

from .backends import (
    ACPSubagentBackend,
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentBackend,
    SubagentMcpServer,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentSteeringCapability,
    SubagentSteeringOutcome,
    SubagentSteeringResult,
    SubagentTurnResult,
    build_subagent_backend,
    build_subagent_backends,
)
from .errors import (
    SubagentNotConnectedError,
    SubagentOperationNotSupported,
    SubagentPermissionError,
    SubagentRunStoppedError,
    SubagentServiceClosingError,
    SubagentSteeringError,
    SubagentThreadBusyError,
)
from .models import (
    SteeringDelivery,
    SubagentActivity,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
    SubagentPermissionOption,
)
from .reconciler import SubagentServiceReconciler
from .runner import SubagentJobRunner
from .service import JUDGE_MCP_SERVER_NAME, JUDGE_SUBAGENT_NAME, JUDGE_TOKEN_HEADER, SubagentService

__all__ = [
    "JUDGE_MCP_SERVER_NAME",
    "JUDGE_SUBAGENT_NAME",
    "JUDGE_TOKEN_HEADER",
    "ACPSubagentBackend",
    "SteeringDelivery",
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
    "SubagentRunStoppedError",
    "SubagentService",
    "SubagentServiceClosingError",
    "SubagentServiceReconciler",
    "SubagentSessionContext",
    "SubagentStatus",
    "SubagentSteeringCapability",
    "SubagentSteeringError",
    "SubagentSteeringOutcome",
    "SubagentSteeringResult",
    "SubagentThreadBusyError",
    "SubagentTurnResult",
    "build_subagent_backend",
    "build_subagent_backends",
]
