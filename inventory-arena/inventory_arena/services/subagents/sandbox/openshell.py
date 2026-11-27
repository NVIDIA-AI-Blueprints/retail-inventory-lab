# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed wrapper over the OpenShell CLI for sandboxed Arena agents.

Every call is an argv list run without a shell, with stdin closed. Sandboxes are
addressed only by exact name (``arena-<12 lowercase hex>``) and listed only by an
exact label selector, so no call can select sandboxes by pattern: there is no
``--all``, no name-less command, and no provider auto-creation flag.

Output shapes are read from the 0.1.8 help and the synthetic samples of the
create and get responses (top-level ``name``, ``id``, ``phase``, ``labels`` and
``configuration_admission.state``). Those shapes are unverified against a live
gateway. Parsing reads only those keys and tolerates missing ones. The
sandbox-not-found check matches the exact message ``sandbox not found`` in the
captured error text, which is also unverified for ``sandbox get``.

Errors carry fixed sentences only; raw CLI output is never copied into them.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol

from .gpus import GpuFlags
from .mounts import Mount, docker_driver_config

EXECUTABLE = "openshell"
VERSION_TIMEOUT_SECONDS = 10.0
GET_TIMEOUT_SECONDS = 10.0
LIST_TIMEOUT_SECONDS = 10.0
DELETE_TIMEOUT_SECONDS = 15.0
# Added to the configured provisioning budget for sandbox create.
CREATE_GRACE_SECONDS = 30.0
MAX_LIST_PAGES = 100
OUTPUT_LIMIT_BYTES = 1024 * 1024
KILL_WAIT_SECONDS = 5.0
TIMEOUT_EXIT_CODE = 124
NOT_FOUND_MESSAGE = "sandbox not found"
MANAGED_LABEL = "arena-managed"
SCHEMA_LABEL = "arena-schema"
PROJECT_LABEL = "arena-project"
SUBAGENT_LABEL = "arena-subagent"
RUN_LABEL = "arena-run"
LABEL_SCHEMA_VERSION = "1"

SANDBOX_NAME_PATTERN = re.compile(r"arena-[0-9a-f]{12}")
LABEL_VALUE_PATTERN = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._-]{0,61}[A-Za-z0-9])?")
LABEL_KEY_PATTERN = re.compile(r"[a-z][a-z0-9-]{0,62}")
GATEWAY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
PROVIDER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
ENV_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
VERSION_PATTERN = re.compile(r"^openshell (\d+\.\d+\.\d+)\b", re.MULTILINE)
COMMAND_ENV: Mapping[str, str] = {"OPENSHELL_COLOR": "never"}


class CliError(RuntimeError):
    """Base class for OpenShell wrapper failures; messages are fixed sentences."""


class CliNotFound(CliError):
    """The openshell executable is not on PATH."""

    def __init__(self) -> None:
        super().__init__("The openshell executable was not found on PATH.")


class CliTimeout(CliError):
    """An openshell call did not finish within its time limit."""

    def __init__(self) -> None:
        super().__init__("An openshell call did not finish within its time limit.")


class CliFailed(CliError):
    """An openshell call exited with a nonzero status; its output is not included."""

    def __init__(self, returncode: int) -> None:
        super().__init__(f"An openshell call exited with status {returncode}.")
        self.returncode = returncode


class CliParseError(CliError):
    """openshell printed output that does not have the expected shape."""

    def __init__(self) -> None:
        super().__init__("openshell printed output that Arena could not read.")


@dataclass(frozen=True, slots=True)
class CommandResult:
    """The outcome of one subprocess; ``timed_out`` means the process group was killed."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class CommandRunner(Protocol):
    """Runs argv without a shell and returns its bounded output."""

    async def __call__(
        self, argv: Sequence[str], *, timeout: float, env: Mapping[str, str]
    ) -> CommandResult: ...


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
            await asyncio.wait_for(process.wait(), timeout=KILL_WAIT_SECONDS)
        return CommandResult(TIMEOUT_EXIT_CODE, "", "", timed_out=True)
    except asyncio.CancelledError:
        _kill_group(process.pid)
        raise
    returncode = process.returncode if process.returncode is not None else 1
    return CommandResult(returncode, _bounded(stdout), _bounded(stderr))


def _kill_group(pid: int) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def _bounded(data: bytes) -> str:
    return data[:OUTPUT_LIMIT_BYTES].decode("utf-8", errors="replace")


def sandbox_name(project: str, run_id: str) -> str:
    """Return ``arena-`` plus 12 hex digits derived from the project and run; 18 characters in all.

    ``project`` is the project's label value (the 16-hex project digest). The full
    run id lives in the ``arena-run`` label, not in the name.
    """
    if not _is_label_value(project) or not _is_label_value(run_id):
        raise ValueError("project and run identifiers must be valid label values")
    digest = sha256(f"{project}:{run_id}".encode()).hexdigest()[:12]
    return f"arena-{digest}"


def sandbox_labels(*, project: str, subagent: str, run_id: str) -> dict[str, str]:
    """Return the labels that bind a sandbox to its project, subagent and run, in creation order."""
    labels = {
        MANAGED_LABEL: "true",
        SCHEMA_LABEL: LABEL_SCHEMA_VERSION,
        PROJECT_LABEL: project,
        SUBAGENT_LABEL: subagent,
        RUN_LABEL: run_id,
    }
    for value in labels.values():
        if not _is_label_value(value):
            raise ValueError("label values must be at most 63 characters of letters, digits, '.', '_' or '-'")
    return labels


def label_selector(project: str) -> str:
    """Return the exact selector that matches every managed sandbox of one project."""
    if not _is_label_value(project):
        raise ValueError("project must be a valid label value")
    return f"{MANAGED_LABEL}=true,{PROJECT_LABEL}={project}"


def _is_label_value(value: str) -> bool:
    return LABEL_VALUE_PATTERN.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class SandboxInfo:
    """The fields Arena reads from a sandbox response; each is None when the key is absent."""

    name: str | None
    sandbox_id: str | None
    phase: str | None
    labels: Mapping[str, str] = field(default_factory=dict)
    admission_state: str | None = None


@dataclass(frozen=True, slots=True)
class SandboxCreateSpec:
    """Everything one ``sandbox create`` call needs; flags are built only from these fields."""

    name: str
    image: str
    policy_file: Path
    labels: Mapping[str, str]
    gpu: GpuFlags
    mounts: tuple[Mount, ...]
    providers: tuple[str, ...] = ()
    cpu: str | None = None
    memory: str | None = None
    provision_timeout_seconds: float = 300.0


class OpenShellCli:
    """Argv builders (pure) and async calls over an injected command runner.

    Argv builders never run anything, so tests can compare them exactly. The
    async methods run through the runner with the module-level timeouts, which
    tests may shrink by patching the constants.
    """

    def __init__(
        self,
        *,
        runner: CommandRunner = run_command,
        executable: str = EXECUTABLE,
        gateway: str | None = None,
    ) -> None:
        if gateway is not None and GATEWAY_PATTERN.fullmatch(gateway) is None:
            raise ValueError("the gateway name is not valid")
        self._runner = runner
        self._executable = executable
        self._gateway = gateway

    def version_argv(self) -> list[str]:
        """Return the version probe; the gateway pin is not applied to ``--version``."""
        return [self._executable, "--version"]

    def sandbox_create_argv(self, spec: SandboxCreateSpec) -> list[str]:
        """Return the create argv: name, image, policy file, labels, providers, GPU flags, limits and one driver config.

        Unverified: the output of create is parsed as JSON with the synthetic
        sample's keys, and the mount driver configuration is not verified on a gateway.
        """
        _check_name(spec.name)
        _check_plain(spec.image, "image")
        for key, value in spec.labels.items():
            if LABEL_KEY_PATTERN.fullmatch(key) is None or not _is_label_value(value):
                raise ValueError("sandbox labels must use valid keys and label values")
        for provider in spec.providers:
            if PROVIDER_PATTERN.fullmatch(provider) is None:
                raise ValueError("provider names must be OpenShell provider names")
        _check_gpu_args(spec.gpu.args)
        argv = self._scoped(
            "sandbox", "create", "--name", spec.name, "--from", spec.image, "--policy", str(spec.policy_file)
        )
        for key, value in spec.labels.items():
            argv += ["--label", f"{key}={value}"]
        for provider in spec.providers:
            argv += ["--provider", provider]
        argv += list(spec.gpu.args)
        if spec.cpu is not None:
            _check_plain(spec.cpu, "cpu limit")
            argv += ["--cpu", spec.cpu]
        if spec.memory is not None:
            _check_plain(spec.memory, "memory limit")
            argv += ["--memory", spec.memory]
        driver = docker_driver_config(spec.mounts, spec.gpu.cdi_devices)
        if driver is not None:
            argv += ["--driver-config-json", json.dumps(driver, separators=(",", ":"), sort_keys=True)]
        argv += ["--no-credential-warnings", "-o", "json"]
        return argv

    def sandbox_get_argv(self, name: str) -> list[str]:
        """Return the exact-name get argv."""
        _check_name(name)
        return self._scoped("sandbox", "get", name, "-o", "json")

    def sandbox_list_argv(self, project: str, *, page_token: str | None = None) -> list[str]:
        """Return the list argv filtered by the project's exact label selector, one page per call."""
        argv = self._scoped("sandbox", "list", "--selector", label_selector(project), "-o", "json")
        if page_token is not None:
            _check_plain(page_token, "page token")
            argv += ["--page-token", page_token]
        return argv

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
    ) -> list[str]:
        """Return the argv that runs an ACP adapter inside the sandbox over stdin and stdout.

        ``command`` is the adapter executable and its arguments, passed after
        ``--`` so none of them is read as an option. Environment pairs are passed
        as ``--env KEY=VALUE`` in the given order.

        Unverified: that ``sandbox exec`` carries ACP stdio without a size or
        delay problem; the 4 MiB stdin cap and the start delay are not measured here.
        """
        _check_name(name)
        if not workdir.startswith("/") or "\0" in workdir or "\n" in workdir:
            raise ValueError("the working directory must be an absolute path")
        if not command or not command[0]:
            raise ValueError("the sandbox command must name an executable")
        argv = self._scoped(
            "sandbox",
            "exec",
            "-n",
            name,
            "--no-tty",
            "--no-login-shell",
            "--timeout",
            "0",
            "--workdir",
            workdir,
        )
        for key, value in env:
            if ENV_KEY_PATTERN.fullmatch(key) is None or "\0" in value or "\n" in value:
                raise ValueError("environment entries must be KEY=VALUE pairs without line breaks")
            argv += ["--env", f"{key}={value}"]
        argv += ["--", *command]
        return argv

    async def version(self) -> str:
        """Return the installed CLI version, such as ``0.1.8``."""
        result = await self._execute(self.version_argv(), timeout=VERSION_TIMEOUT_SECONDS)
        _require_success(result)
        match = VERSION_PATTERN.search(result.stdout)
        if match is None:
            raise CliParseError()
        return match.group(1)

    async def sandbox_create(self, spec: SandboxCreateSpec) -> SandboxInfo:
        """Create one sandbox and return the fields of its response."""
        argv = self.sandbox_create_argv(spec)
        result = await self._execute(argv, timeout=spec.provision_timeout_seconds + CREATE_GRACE_SECONDS)
        _require_success(result)
        info = _parse_sandbox(_json_object(result.stdout))
        if info.name is not None and info.name != spec.name:
            raise CliParseError()
        return info

    async def sandbox_get(self, name: str) -> SandboxInfo | None:
        """Return the sandbox, or None only when the gateway's message is exactly ``sandbox not found``."""
        result = await self._execute(self.sandbox_get_argv(name), timeout=GET_TIMEOUT_SECONDS)
        if result.returncode != 0:
            if is_sandbox_not_found(result.stderr):
                return None
            raise CliFailed(result.returncode)
        return _parse_sandbox(_json_object(result.stdout))

    async def sandbox_list(self, project: str) -> list[SandboxInfo]:
        """Return every sandbox the exact project selector matches, following page tokens."""
        sandboxes: list[SandboxInfo] = []
        token: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_LIST_PAGES):
            result = await self._execute(
                self.sandbox_list_argv(project, page_token=token), timeout=LIST_TIMEOUT_SECONDS
            )
            _require_success(result)
            payload = _json_object(result.stdout)
            entries = payload.get("sandboxes", [])
            if not isinstance(entries, list):
                raise CliParseError()
            for entry in entries:
                if not isinstance(entry, dict):
                    raise CliParseError()
                sandboxes.append(_parse_sandbox(entry))
            next_token = _optional_str(payload.get("next_page_token")) or ""
            if not next_token:
                return sandboxes
            if next_token in seen:
                raise CliParseError()
            seen.add(next_token)
            token = next_token
        raise CliParseError()

    async def sandbox_delete(self, name: str) -> None:
        """Request deletion. A successful exit is not proof of absence; verify with ``sandbox_get``."""
        result = await self._execute(self.sandbox_delete_argv(name), timeout=DELETE_TIMEOUT_SECONDS)
        _require_success(result)

    def _scoped(self, *args: str) -> list[str]:
        prefix = [self._executable]
        if self._gateway is not None:
            prefix += ["-g", self._gateway]
        return [*prefix, *args]

    async def _execute(self, argv: Sequence[str], *, timeout: float) -> CommandResult:
        try:
            result = await self._runner(argv, timeout=timeout, env=COMMAND_ENV)
        except FileNotFoundError:
            raise CliNotFound() from None
        if result.timed_out:
            raise CliTimeout()
        return result


def is_sandbox_not_found(stderr: str) -> bool:
    """Return True when the error text carries the exact sandbox-not-found message.

    The text is collapsed so that miette's box glyphs and line wraps do not matter.
    """
    normalized = " ".join(stderr.replace("\u2502", " ").replace("\u00d7", " ").split())
    return f'message: "{NOT_FOUND_MESSAGE}"' in normalized


def _require_success(result: CommandResult) -> None:
    if result.returncode != 0:
        raise CliFailed(result.returncode)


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
    admission = payload.get("configuration_admission")
    admission_state = _optional_str(admission.get("state")) if isinstance(admission, dict) else None
    return SandboxInfo(
        name=_optional_str(payload.get("name")),
        sandbox_id=_optional_str(payload.get("id")),
        phase=_optional_str(payload.get("phase")),
        labels=labels,
        admission_state=admission_state,
    )


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _check_name(name: str) -> None:
    if SANDBOX_NAME_PATTERN.fullmatch(name) is None:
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
