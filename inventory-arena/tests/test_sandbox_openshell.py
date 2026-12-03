# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the OpenShell CLI wrapper: argv builders, parsing, and typed errors.

The real openshell binary is never run; a recording runner returns canned results.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from inventory_arena.services.sandbox.errors import CliFailed, CliNotFound, CliParseError, CliTimeout
from inventory_arena.services.sandbox.gpus import gpu_flags
from inventory_arena.services.sandbox.models import CommandResult, Mount, SandboxCreateSpec, SandboxInfo
from inventory_arena.services.sandbox.openshell import (
    OpenShellCli,
    sandbox_labels,
    sandbox_name,
)

PROJECT = "0123456789abcdef"
NAME = sandbox_name(PROJECT, "developer")
POLICY = Path("/agent/projects/p/sandbox-policies/developer.yaml")
NOT_FOUND_STDERR = (
    "Error:   \N{MULTIPLICATION SIGN} code: 'Some requested entity was not found',\n"
    "  \N{BOX DRAWINGS LIGHT VERTICAL} message: \"sandbox not found\"\n"
)


class RecordingRunner:
    """Returns canned results in order and records every call."""

    def __init__(self, *results: CommandResult | BaseException) -> None:
        self._results = list(results) or [CommandResult(0, "", "")]
        self.calls: list[list[str]] = []

    async def __call__(self, argv: Sequence[str], *, timeout: float, env: Mapping[str, str]) -> CommandResult:
        assert env == {"OPENSHELL_COLOR": "never"}
        assert timeout > 0
        self.calls.append(list(argv))
        item = self._results.pop(0) if len(self._results) > 1 else self._results[0]
        if isinstance(item, BaseException):
            raise item
        return item


def _spec(**overrides: object) -> SandboxCreateSpec:
    values: dict[str, object] = {
        "name": NAME,
        "image": None,
        "policy_file": POLICY,
        "labels": sandbox_labels(project=PROJECT, subagent="developer"),
        "gpu": gpu_flags("all"),
        "mounts": (
            Mount("bind", "/ws", "/ws", read_only=True),
            Mount("bind", "/ws/src", "/ws/src", read_only=False),
            Mount("volume", "arena-0123456789abcdef-developer", "/sandbox", read_only=False),
        ),
        "providers": ("arena-model",),
        "command": ("sleep", "infinity"),
    }
    values.update(overrides)
    return SandboxCreateSpec(**values)  # type: ignore[arg-type]


def test_names_are_stable_per_project_and_subagent() -> None:
    """Each subagent of a project has one sandbox name of the fixed form."""
    assert sandbox_name(PROJECT, "developer") == NAME
    assert sandbox_name(PROJECT, "judge") != NAME
    assert sandbox_name("fedcba9876543210", "developer") != NAME
    assert len(NAME) == len("arena-") + 12
    with pytest.raises(ValueError):
        sandbox_name("bad value", "developer")


def test_labels_name_the_project_and_subagent() -> None:
    """Labels bind a sandbox to its project and subagent."""
    assert sandbox_labels(project=PROJECT, subagent="judge") == {
        "arena-managed": "true",
        "arena-schema": "2",
        "arena-project": PROJECT,
        "arena-subagent": "judge",
    }
    with pytest.raises(ValueError):
        sandbox_labels(project=PROJECT, subagent="x" * 64)


def test_create_argv_without_an_image_uses_the_default_image() -> None:
    """No --from is passed without an image; mounts and CDI devices share one driver config."""
    argv = OpenShellCli(gateway="local").sandbox_create_argv(_spec())

    driver = {
        "docker": {
            "cdi_devices": ["nvidia.com/gpu=all"],
            "mounts": [
                {"read_only": True, "source": "/ws", "target": "/ws", "type": "bind"},
                {"read_only": False, "source": "/ws/src", "target": "/ws/src", "type": "bind"},
                {
                    "read_only": False,
                    "source": "arena-0123456789abcdef-developer",
                    "target": "/sandbox",
                    "type": "volume",
                },
            ],
        }
    }
    assert argv == [
        "openshell", "-g", "local", "sandbox", "create", "--name", NAME, "--policy", str(POLICY),
        "--label", "arena-managed=true", "--label", "arena-schema=2",
        "--label", f"arena-project={PROJECT}", "--label", "arena-subagent=developer",
        "--provider", "arena-model", "--gpu",
        "--driver-config-json", json.dumps(driver, separators=(",", ":"), sort_keys=True),
        "--detach", "--no-tty", "--no-auto-providers", "--no-credential-warnings", "-o", "json",
        "--", "sleep", "infinity",
    ]
    assert "--from" not in argv


def test_create_argv_with_an_image_and_a_gpu_count() -> None:
    """A configured image is passed with --from, and a count is passed to --gpu."""
    argv = OpenShellCli().sandbox_create_argv(
        _spec(image="registry.example/agent:1", gpu=gpu_flags(2), mounts=(), command=()),
    )

    assert argv[argv.index("--from") + 1] == "registry.example/agent:1"
    assert argv[argv.index("--gpu") + 1] == "2"
    assert "--driver-config-json" not in argv
    assert "--" not in argv


@pytest.mark.parametrize(
    "overrides",
    [{"image": "-rm"}, {"image": "two words"}, {"providers": ("bad provider",)}, {"name": "arena-XYZ"}],
)
def test_create_argv_rejects_values_that_are_not_one_argument(overrides: dict[str, object]) -> None:
    """Values that could be read as options or split into several arguments are refused."""
    with pytest.raises(ValueError):
        OpenShellCli().sandbox_create_argv(_spec(**overrides))


def test_exec_argv_passes_only_the_given_environment_after_the_options() -> None:
    """The adapter command follows --, so none of its arguments is read as an exec option."""
    argv = OpenShellCli().sandbox_exec_argv(
        name=NAME, workdir="/ws", env=[("INITIAL_AGENT_MODE", "agent")], command=["npx", "-y", "@a/b@1", "--help"],
    )

    assert argv == [
        "openshell", "sandbox", "exec", "-n", NAME, "--no-tty", "--no-login-shell", "--timeout", "0",
        "--workdir", "/ws", "--env", "INITIAL_AGENT_MODE=agent", "--", "npx", "-y", "@a/b@1", "--help",
    ]
    with pytest.raises(ValueError):
        OpenShellCli().sandbox_exec_argv(name=NAME, workdir="relative", env=[], command=["npx"])
    with pytest.raises(ValueError):
        OpenShellCli().sandbox_exec_argv(name=NAME, workdir="/ws", env=[("BAD KEY", "x")], command=["npx"])


def test_get_parses_the_sandbox_and_reports_a_missing_one_as_none() -> None:
    """A found sandbox is parsed; the exact not-found message is None; any other failure raises."""
    payload = json.dumps({"name": NAME, "phase": "Ready", "labels": {"arena-project": PROJECT, "n": 1}})
    found = asyncio.run(OpenShellCli(runner=RecordingRunner(CommandResult(0, payload, ""))).sandbox_get(NAME))
    assert found == SandboxInfo(name=NAME, phase="Ready", labels={"arena-project": PROJECT})

    missing = OpenShellCli(runner=RecordingRunner(CommandResult(1, "", NOT_FOUND_STDERR)))
    assert asyncio.run(missing.sandbox_get(NAME)) is None

    failing = OpenShellCli(runner=RecordingRunner(CommandResult(1, "", "connection refused")))
    with pytest.raises(CliFailed):
        asyncio.run(failing.sandbox_get(NAME))


def test_errors_are_typed_and_carry_no_cli_output() -> None:
    """A missing executable, a timeout, unreadable output, and a failure are typed errors with fixed messages."""
    with pytest.raises(CliNotFound, match="not on PATH"):
        asyncio.run(OpenShellCli(runner=RecordingRunner(FileNotFoundError())).sandbox_get(NAME))
    with pytest.raises(CliTimeout, match="sandbox get did not finish"):
        asyncio.run(OpenShellCli(runner=RecordingRunner(CommandResult(124, "", "", timed_out=True))).sandbox_get(NAME))
    with pytest.raises(CliParseError):
        asyncio.run(OpenShellCli(runner=RecordingRunner(CommandResult(0, "[1]", ""))).sandbox_get(NAME))
    secret = CommandResult(3, "", "token=supersecret")
    with pytest.raises(CliFailed) as failure:
        asyncio.run(OpenShellCli(runner=RecordingRunner(secret)).sandbox_delete(NAME))
    assert str(failure.value) == "openshell sandbox delete exited with status 3"
