# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell sandbox selection and primitives for subagent runs."""

from .decision import ExecutionDecision, ExecutionMode, decide_execution
from .gpus import GpuFlags, GpuRequest, gpu_flags
from .mounts import (
    Mount,
    MountError,
    MountPlan,
    MountRequest,
    Role,
    docker_driver_config,
    plan_mounts,
)
from .openshell import (
    CliError,
    CliFailed,
    CliNotFound,
    CliParseError,
    CliTimeout,
    CommandResult,
    CommandRunner,
    OpenShellCli,
    SandboxCreateSpec,
    SandboxInfo,
    run_command,
    sandbox_labels,
    sandbox_name,
)
from .policy import ArenaListener, GeneratedPolicy, build_policy

__all__ = [
    "ArenaListener",
    "CliError",
    "CliFailed",
    "CliNotFound",
    "CliParseError",
    "CliTimeout",
    "CommandResult",
    "CommandRunner",
    "ExecutionDecision",
    "ExecutionMode",
    "GeneratedPolicy",
    "GpuFlags",
    "GpuRequest",
    "Mount",
    "MountError",
    "MountPlan",
    "MountRequest",
    "OpenShellCli",
    "Role",
    "SandboxCreateSpec",
    "SandboxInfo",
    "build_policy",
    "decide_execution",
    "docker_driver_config",
    "gpu_flags",
    "plan_mounts",
    "run_command",
    "sandbox_labels",
    "sandbox_name",
]
