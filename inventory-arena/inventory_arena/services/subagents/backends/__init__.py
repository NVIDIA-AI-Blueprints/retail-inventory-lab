# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend implementations for configured subagents."""

from __future__ import annotations

from collections.abc import Mapping

from ....config import EvaluationConfig, SubagentConfig
from .acp import ACPSubagentBackend
from .acp.process import ProcessExecutor
from .acp.toolchain import ACPToolchain
from .evaluation import EvaluationProcessBackend
from .protocol import SubagentBackend


def build_subagent_backend(
    name: str, config: SubagentConfig, description: str, executor: ProcessExecutor | None = None,
) -> SubagentBackend:
    """Create the backend that a subagent's configuration type selects.

    An ACP subagent starts one adapter per session, on the host or through its
    ``executor``, such as an OpenShell sandbox's, so that no adapter outlives
    its run wherever it runs.
    """
    if isinstance(config, EvaluationConfig):
        return EvaluationProcessBackend(name=name, config=config, description=description)
    toolchain = (
        ACPToolchain(setup_command=config.setup_command, executable=config.command)
        if config.setup_command is not None else None
    )
    return ACPSubagentBackend(name=name, config=config, description=description, executor=executor, toolchain=toolchain)


def build_subagent_backends(
    configs: dict[str, SubagentConfig],
    descriptions: dict[str, str],
    executors: Mapping[str, ProcessExecutor] | None = None,
) -> dict[str, SubagentBackend]:
    """Create backend objects for configured subagents; ``executors`` start some subagents' adapters elsewhere."""
    executors = executors or {}
    return {
        name: build_subagent_backend(name, config, descriptions[name], executors.get(name))
        for name, config in configs.items()
    }


__all__ = [
    "ACPSubagentBackend",
    "EvaluationProcessBackend",
    "ProcessExecutor",
    "SubagentBackend",
    "build_subagent_backend",
    "build_subagent_backends",
]
