# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell sandbox selection and primitives for subagent runs."""

from .decision import ExecutionDecision, ExecutionMode, decide_environment_failure, decide_execution
from .errors import SandboxCleanupError, SandboxEnvironmentError, SandboxRunPathsError
from .gpus import GpuFlags, GpuRequest, gpu_device_paths, gpu_flags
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
from .policy import ArenaListener, GeneratedPolicy, build_policy, listener_url
from .settings import SandboxLaunch, SandboxSettings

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
    "SandboxCleanupError",
    "SandboxCreateSpec",
    "SandboxEnvironmentError",
    "SandboxInfo",
    "SandboxLaunch",
    "SandboxRunPathsError",
    "SandboxSettings",
    "build_policy",
    "decide_environment_failure",
    "decide_execution",
    "docker_driver_config",
    "gpu_device_paths",
    "gpu_flags",
    "listener_url",
    "plan_mounts",
    "run_command",
    "sandbox_labels",
    "sandbox_name",
]
