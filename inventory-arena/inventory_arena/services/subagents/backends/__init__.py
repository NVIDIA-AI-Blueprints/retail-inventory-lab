# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend implementations for configured subagents."""

from __future__ import annotations

from ....config import ACPBackendConfig, EvaluationConfig, SubagentConfig
from ..sandbox.openshell import OpenShellCli
from ..sandbox.settings import SandboxLaunch
from .acp import ACPSubagentBackend
from .acp.backend import _INITIAL_AGENT_MODE_ENV_VAR
from .evaluation import EvaluationProcessBackend
from .protocol import (
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentBackend,
    SubagentMcpServer,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
)


def build_subagent_backend(name: str, config: SubagentConfig, description: str) -> SubagentBackend:
    """Create the backend that a subagent's configuration type selects."""
    if isinstance(config, EvaluationConfig):
        return EvaluationProcessBackend(name=name, config=config, description=description)
    return ACPSubagentBackend(name=name, config=config, description=description)


def build_sandboxed_subagent_backend(
    name: str, config: ACPBackendConfig, description: str, launch: SandboxLaunch,
) -> SubagentBackend:
    """Create the ACP backend for one sandboxed run; its agent starts inside the run's sandbox.

    The adapter's state variable points at the configured container path, its
    session mode is passed as configured, and the run's own scratch variables
    come from ``launch``. Only these ``--env`` pairs reach the sandbox; no host
    environment is copied into it.
    """
    env: list[tuple[str, str]] = []
    state_variable = getattr(config, "state_env_var", None)
    if config.container_path is not None and isinstance(state_variable, str):
        env.append((state_variable, config.container_path))
    if config.session_mode is not None:
        env.append((_INITIAL_AGENT_MODE_ENV_VAR, config.session_mode))
    env.extend(launch.env)
    argv = OpenShellCli(gateway=launch.gateway).sandbox_exec_argv(
        name=launch.sandbox_name,
        workdir=launch.workdir,
        env=env,
        command=(config.command, *config.args),
    )
    return ACPSubagentBackend(name=name, config=config, description=description, launch_argv=tuple(argv))


def build_subagent_backends(
    configs: dict[str, SubagentConfig],
    descriptions: dict[str, str],
) -> dict[str, SubagentBackend]:
    """Create backend objects for configured subagents."""
    return {name: build_subagent_backend(name, config, descriptions[name]) for name, config in configs.items()}


__all__ = [
    "ACPSubagentBackend",
    "EvaluationProcessBackend",
    "SubagentActivitySink",
    "SubagentActivityUpdate",
    "SubagentBackend",
    "SubagentMcpServer",
    "SubagentReconciliation",
    "SubagentReconciliationAction",
    "SubagentSessionContext",
    "SubagentStatus",
    "SubagentTurnResult",
    "build_sandboxed_subagent_backend",
    "build_subagent_backend",
    "build_subagent_backends",
]
