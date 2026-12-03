# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed wrapper over the OpenShell CLI for Arena's agent sandboxes.

Every call is an argv list run without a shell, with stdin closed. Sandboxes are
addressed only by exact name (``arena-<12 lowercase hex>``), so no call selects
sandboxes by pattern.

Output shapes come from the 0.1.8 help and earlier local probes (top-level
``name``, ``phase`` and ``labels``); they are unverified against a live gateway.
Parsing reads only those keys and tolerates missing ones. Errors carry fixed
sentences; raw CLI output is never copied into them.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
from collections.abc import Mapping, Sequence
from contextlib import suppress
from hashlib import sha256
from typing import Any, Protocol

from .errors import CliFailed, CliNotFound, CliParseError, CliTimeout
from .models import CommandResult, Mount, SandboxCreateSpec, SandboxInfo

EXECUTABLE = "openshell"
_GET_TIMEOUT_SECONDS = 10.0
_DELETE_TIMEOUT_SECONDS = 15.0
_CREATE_TIMEOUT_SECONDS = 330.0
_OUTPUT_LIMIT_BYTES = 1024 * 1024
_KILL_WAIT_SECONDS = 5.0
_TIMEOUT_EXIT_CODE = 124
_NOT_FOUND_MESSAGE = "sandbox not found"
MANAGED_LABEL = "arena-managed"
_SCHEMA_LABEL = "arena-schema"
PROJECT_LABEL = "arena-project"
SUBAGENT_LABEL = "arena-subagent"
_LABEL_SCHEMA_VERSION = "2"
# Gateway and provider metadata live under the user's configuration directories, so CLI calls keep the environment.
_COMMAND_ENV: Mapping[str, str] = {"OPENSHELL_COLOR": "never"}

_SANDBOX_NAME_PATTERN = re.compile(r"arena-[0-9a-f]{12}")
_LABEL_VALUE_PATTERN = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._-]{0,61}[A-Za-z0-9])?")
_LABEL_KEY_PATTERN = re.compile(r"[a-z][a-z0-9-]{0,62}")
_OPENSHELL_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
ENV_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class CommandRunner(Protocol):
    """Runs argv without a shell and returns its bounded output."""

    async def __call__(self, argv: Sequence[str], *, timeout: float, env: Mapping[str, str]) -> CommandResult: ...


async def run_command(argv: Sequence[str], *, timeout: float, env: Mapping[str, str]) -> CommandResult:
    """Run argv in its own session with stdin closed and output capped at one mebibyte.

    On timeout or cancellation the whole process group is killed. A missing
    executable raises ``FileNotFoundError`` for the caller to translate.
    """
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, **env},
        start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except TimeoutError:
        _kill_group(process.pid)
        with suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=_KILL_WAIT_SECONDS)
        return CommandResult(_TIMEOUT_EXIT_CODE, "", "", timed_out=True)
    except asyncio.CancelledError:
        _kill_group(process.pid)
        raise
    returncode = process.returncode if process.returncode is not None else 1
    return CommandResult(returncode, _bounded(stdout), _bounded(stderr))


def _kill_group(pid: int) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def _bounded(data: bytes) -> str:
    return data[:_OUTPUT_LIMIT_BYTES].decode("utf-8", errors="replace")


def sandbox_name(project: str, subagent: str) -> str:
    """Return the subagent's sandbox name: ``arena-`` and 12 hex digits of the project and subagent."""
    if not _is_label_value(project) or not _is_label_value(subagent):
        raise ValueError("project and subagent must be valid label values")
    return f"arena-{sha256(f'{project}:{subagent}'.encode()).hexdigest()[:12]}"


def sandbox_labels(*, project: str, subagent: str) -> dict[str, str]:
    """Return the labels that bind a sandbox to its project and subagent."""
    labels = {
        MANAGED_LABEL: "true",
        _SCHEMA_LABEL: _LABEL_SCHEMA_VERSION,
        PROJECT_LABEL: project,
        SUBAGENT_LABEL: subagent,
    }
    if not all(_is_label_value(value) for value in labels.values()):
        raise ValueError("label values must be at most 63 letters, digits, '.', '_' or '-'")
    return labels


def _is_label_value(value: str) -> bool:
    return _LABEL_VALUE_PATTERN.fullmatch(value) is not None


def _docker_driver_config(mounts: Sequence[Mount], cdi_devices: Sequence[str]) -> dict[str, object] | None:
    """Return the ``--driver-config-json`` object for mounts and CDI devices, or None when both are empty."""
    docker: dict[str, object] = {}
    if mounts:
        docker["mounts"] = [
            {"type": mount.kind, "source": mount.source, "target": mount.target, "read_only": mount.read_only}
            for mount in mounts
        ]
    if cdi_devices:
        docker["cdi_devices"] = list(cdi_devices)
    return {"docker": docker} if docker else None


class OpenShellCli:
    """Argv builders (pure) and async calls over an injected command runner.

    Argv builders never run anything, so tests can compare them exactly. The
    async methods run through the runner with the module-level timeouts.
    """

    def __init__(
        self,
        *,
        runner: CommandRunner = run_command,
        executable: str = EXECUTABLE,
        gateway: str | None = None,
    ) -> None:
        if gateway is not None and _OPENSHELL_NAME_PATTERN.fullmatch(gateway) is None:
            raise ValueError("the gateway name is not valid")
        self._runner = runner
        self._executable = executable
        self._gateway = gateway

    def sandbox_create_argv(self, spec: SandboxCreateSpec) -> list[str]:
        """Return the create argv: name, image, policy, labels, providers, GPU flags, and one driver config."""
        _check_name(spec.name)
        for key, value in spec.labels.items():
            if _LABEL_KEY_PATTERN.fullmatch(key) is None or not _is_label_value(value):
                raise ValueError("sandbox labels must use valid keys and label values")
        for provider in spec.providers:
            if _OPENSHELL_NAME_PATTERN.fullmatch(provider) is None:
                raise ValueError("provider names must be OpenShell provider names")
        _check_gpu_args(spec.gpu.args)
        argv = self._scoped("sandbox", "create", "--name", spec.name)
        if spec.image is not None:
            _check_plain(spec.image, "image")
            argv += ["--from", spec.image]
        argv += ["--policy", str(spec.policy_file)]
        for key, value in spec.labels.items():
            argv += ["--label", f"{key}={value}"]
        for provider in spec.providers:
            argv += ["--provider", provider]
        argv += list(spec.gpu.args)
        driver = _docker_driver_config(spec.mounts, spec.gpu.cdi_devices)
        if driver is not None:
            argv += ["--driver-config-json", json.dumps(driver, separators=(",", ":"), sort_keys=True)]
        # Start the main process in the background without prompting; Arena runs agents with ``sandbox exec``.
        argv += ["--detach", "--no-tty", "--no-auto-providers", "--no-credential-warnings", "-o", "json"]
        if spec.command:
            if not spec.command[0]:
                raise ValueError("the sandbox's main command must name an executable")
            argv += ["--", *spec.command]
        return argv

    def sandbox_get_argv(self, name: str) -> list[str]:
        """Return the exact-name get argv."""
        _check_name(name)
        return self._scoped("sandbox", "get", name, "-o", "json")

    def sandbox_delete_argv(self, name: str) -> list[str]:
        """Return the exact-name delete argv; there is no delete-all form."""
        _check_name(name)
        return self._scoped("sandbox", "delete", name)

    def sandbox_exec_argv(
        self,
        *,
        name: str,
        workdir: str,
        env: Sequence[tuple[str, str]],
        command: Sequence[str],
        tty: bool = False,
    ) -> list[str]:
        """Return the argv that runs a command in the sandbox over stdin and stdout, or on a terminal with ``tty``.

        ``command`` follows ``--`` so none of it is read as an option. ``env`` pairs
        become ``--env KEY=VALUE``, which OpenShell reserves for values that are
        not secret; callers never pass credentials here.
        """
        _check_name(name)
        if not workdir.startswith("/") or "\0" in workdir or "\n" in workdir:
            raise ValueError("the working directory must be an absolute path")
        if not command or not command[0]:
            raise ValueError("the sandbox command must name an executable")
        argv = self._scoped(
            "sandbox", "exec", "-n", name, "--tty" if tty else "--no-tty", "--no-login-shell", "--timeout", "0",
            "--workdir", workdir,
        )
        for key, value in env:
            if ENV_KEY_PATTERN.fullmatch(key) is None or "\0" in value or "\n" in value:
                raise ValueError("environment entries must be KEY=VALUE pairs without line breaks")
            argv += ["--env", f"{key}={value}"]
        return [*argv, "--", *command]

    async def sandbox_create(self, spec: SandboxCreateSpec) -> None:
        """Create one sandbox; readiness is checked separately with ``sandbox_get``."""
        argv = self.sandbox_create_argv(spec)
        _require_success("sandbox create", await self._execute("sandbox create", argv, _CREATE_TIMEOUT_SECONDS))

    async def sandbox_get(self, name: str) -> SandboxInfo | None:
        """Return the sandbox, or None only when the gateway says ``sandbox not found``."""
        result = await self._execute("sandbox get", self.sandbox_get_argv(name), _GET_TIMEOUT_SECONDS)
        if result.returncode != 0:
            if _is_sandbox_not_found(result.stderr):
                return None
            raise CliFailed("sandbox get", result.returncode)
        return _parse_sandbox(_json_object(result.stdout))

    async def sandbox_delete(self, name: str) -> None:
        """Request deletion. A successful exit is not proof of absence; check with ``sandbox_get``."""
        argv = self.sandbox_delete_argv(name)
        _require_success("sandbox delete", await self._execute("sandbox delete", argv, _DELETE_TIMEOUT_SECONDS))

    def _scoped(self, *args: str) -> list[str]:
        prefix = [self._executable]
        if self._gateway is not None:
            prefix += ["-g", self._gateway]
        return [*prefix, *args]

    async def _execute(self, action: str, argv: Sequence[str], timeout: float) -> CommandResult:
        try:
            result = await self._runner(argv, timeout=timeout, env=_COMMAND_ENV)
        except FileNotFoundError:
            raise CliNotFound() from None
        if result.timed_out:
            raise CliTimeout(action)
        return result


def _is_sandbox_not_found(stderr: str) -> bool:
    """Return True when the error text carries the exact sandbox-not-found message.

    The text is collapsed so that box-drawing glyphs and line wraps do not matter.
    """
    glyphs = ("\N{BOX DRAWINGS LIGHT VERTICAL}", "\N{MULTIPLICATION SIGN}")
    for glyph in glyphs:
        stderr = stderr.replace(glyph, " ")
    normalized = " ".join(stderr.split())
    return f'message: "{_NOT_FOUND_MESSAGE}"' in normalized


def _require_success(action: str, result: CommandResult) -> None:
    if result.returncode != 0:
        raise CliFailed(action, result.returncode)


def _json_object(text: str) -> dict[str, Any]:
    try:
        payload: object = json.loads(text)
    except ValueError:
        raise CliParseError() from None
    if not isinstance(payload, dict):
        raise CliParseError()
    return payload


def _parse_sandbox(payload: Mapping[str, Any]) -> SandboxInfo:
    raw_labels = payload.get("labels")
    labels: dict[str, str] = {}
    if isinstance(raw_labels, dict):
        labels = {key: value for key, value in raw_labels.items() if isinstance(key, str) and isinstance(value, str)}
    return SandboxInfo(
        name=_optional_str(payload.get("name")), phase=_optional_str(payload.get("phase")), labels=labels,
    )


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _check_name(name: str) -> None:
    if _SANDBOX_NAME_PATTERN.fullmatch(name) is None:
        raise ValueError("sandbox names must be arena- followed by 12 lowercase hexadecimal digits")


def _check_plain(value: str, label: str) -> None:
    if not value or value.startswith("-") or any(char.isspace() or char == "\0" for char in value):
        raise ValueError(f"the {label} must be one plain argument")


def _check_gpu_args(args: Sequence[str]) -> None:
    if tuple(args) in ((), ("--gpu",)):
        return
    if len(args) == 2 and args[0] == "--gpu" and args[1].isdigit() and int(args[1]) >= 1:
        return
    raise ValueError("GPU arguments must be --gpu with an optional positive count")
