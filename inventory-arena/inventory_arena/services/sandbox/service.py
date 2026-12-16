# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manage the OpenShell sandboxes that run ACP subagents.

``sandbox.enable: auto`` (the default) uses sandboxes when the openshell CLI is
installed, ``true`` requires them, and ``false`` never uses them. Startup creates
one long-lived sandbox per ACP subagent and waits until each is ready, so Arena
knows which subagents are sandboxed before it builds their backends. A subagent
whose sandbox is ready gets an executor, a stand-in for
``asyncio.create_subprocess_exec`` that runs the command in the sandbox with
``openshell sandbox exec``. When a sandbox cannot be created, its subagent runs
on the host under ``auto``, with a warning, and every start is refused under
``true``. Arena rechecks sandboxed agents before dispatch and can replace a
missing or stopped sandbox. Shutdown deletes the sandboxes; the agents' home
volumes stay.

Mounts keep their host paths: the project's git work tree (or the project),
except ``.git`` and ``evaluation/secrets/``, and the venv's interpreter
installation read-only, so evaluation code cannot be written and private
evaluation inputs or Git history are not present; ``src/``, ``configs/`` and
``runs/`` read-write for a writing stage; the isolated session directory for
an isolating stage; and a home volume at
``/sandbox/.arena-home``. A writing stage may also change the project's
environment: ``pyproject.toml``, ``uv.lock`` and ``.venv``. A stage with the
judge endpoint may reach only ``/mcp-judge/`` on Arena's API, which OpenShell's
supervisor reaches on the host's loopback address.
"""

from __future__ import annotations

import asyncio
import asyncio.subprocess as aio_subprocess
import contextlib
import getpass
import logging
import os
import shlex
import shutil
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Final

from ...config import ACPBackendConfig, APIConfig, SandboxConfig, project_digest, sandbox_endpoint
from ..eventbus import ApplicationService
from ..subagents.backends import ProcessExecutor
from ..subagents.models import SessionOptions
from .errors import CliError, SandboxRefusedError, SandboxUnavailable, VolumeError
from .gpus import available_gpus, gpu_flags
from .host import interpreter_paths, work_tree, work_tree_mounts
from .models import AgentState, GpuRequest, Mount, SandboxCreateSpec, SandboxedAgent, SandboxInfo
from .openshell import (
    ENV_KEY_PATTERN,
    EXECUTABLE,
    MANAGED_LABEL,
    PROJECT_LABEL,
    SUBAGENT_LABEL,
    OpenShellCli,
    sandbox_labels,
    sandbox_name,
)
from .policy import MODEL_HOSTS, MODEL_WEBSOCKETS, build_policy, judge_url
from .volume import ensure_volume, volume_name

READY_TIMEOUT_SECONDS = 300.0
ABSENCE_TIMEOUT_SECONDS = 60.0
POLL_SECONDS = 1.0
CLOSE_TIMEOUT_SECONDS = 5.0
STATUS_TIMEOUT_SECONDS = 1.0
ADMISSION_TIMEOUT_SECONDS = 2.0
# The agent's home: a volume below the workspace, which OpenShell does not let a mount replace.
AGENT_HOME: Final = "/sandbox/.arena-home"
# The sandbox's main process; agents run beside it with ``sandbox exec``.
MAIN_COMMAND: Final = ("sleep", "infinity")
# The project directories that a writing stage may change: experiment code, configuration, and evidence.
WRITABLE_DIRECTORIES: Final = ("src", "configs", "runs")
# The project environment, which a writing stage may change with ``uv add``; each is mounted when it exists.
ENVIRONMENT_PATHS: Final = ("pyproject.toml", "uv.lock", ".venv")
_READY: Final = "ready"
_STARTING: Final = frozenset({"pending", "provisioning", "creating", "starting", "initializing", "restarting"})
_FAILED: Final = frozenset({"error", "stopped"})
# Arena's values for a process's environment in a sandbox; none is secret (exec --env is for non-secrets).
_SANDBOX_ENV: Final[Mapping[str, str]] = {
    "HOME": AGENT_HOME,
    "NPM_CONFIG_PREFIX": f"{AGENT_HOME}/.local",  # Global npm installs must stay out of read-only /usr.
    "TMPDIR": "/tmp",  # The sandbox's private /tmp, not the host's.
    "SQLITE_TMPDIR": "/tmp",  # Codex migrates its SQLite state through a temporary directory.
    "SHELL": "/bin/sh",
}
# Variables from the process's host environment that are passed on besides the subagent's configured env.
_FORWARDED_ENV: Final = frozenset({"INITIAL_AGENT_MODE"})
# The subagent's env values, written by Arena into its home, which only the user can read. They do not go
# through exec --env, which puts them on the local openshell command line.
_ENV_DIR: Final = ".arena"
_ENV_FILE: Final = "env"
_LOAD_ENV: Final = (
    f'. {AGENT_HOME}/{_ENV_DIR}/{_ENV_FILE} && '
    'export PATH="$HOME/.local/bin:$PATH" && exec "$@"'
)
# The local openshell process keeps what it needs to find its gateway and workspace.
_CLI_ENV_NAMES: Final = frozenset({"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL"})
_CLI_ENV_PREFIXES: Final = ("OPENSHELL_", "XDG_")
_REFUSAL_HINT: Final = "Set sandbox.enable to auto or false to run this agent on the host."
_RECOVERY_HINT: Final = "Check Docker and the OpenShell gateway, then retry the stage. Restart Arena if needed."
# How a sandboxed agent of each preset type signs in; other agents get a shell in their sandbox.
LOGIN_COMMANDS: Final[Mapping[str, tuple[str, ...]]] = {
    "codex": ("codex", "login", "--device-auth"),
    "claude-code": ("claude", "auth", "login"),
}
_LOGIN_SHELL: Final = ("bash", "-l")
# API hosts whose listener accepts connections on 127.0.0.1.
_LOOPBACK_HOSTS: Final = frozenset({"127.0.0.1", "localhost", "0.0.0.0"})
_LOGGER = logging.getLogger(__name__)

class SandboxService(ApplicationService):
    """Own the ACP subagents' OpenShell sandboxes: create them, start processes in them, and delete them.

    The application starts this service before it builds the other services and
    closes it after they stopped, so it takes no part in the event bus.
    """

    service_name: ClassVar[str] = "sandboxes"

    def __init__(
        self,
        *,
        settings: SandboxConfig,
        agents: Mapping[str, SandboxedAgent],
        project_root: Path,
        state_dir: Path,
        api_host: str = "127.0.0.1",
        api_port: int = 57341,
        device_dir: Path = Path("/dev"),
    ) -> None:
        super().__init__()
        self._settings = settings
        self._agents = dict(agents)
        self._project_root = project_root
        self._project = project_digest(project_root)
        self._state_dir = state_dir
        self._device_dir = device_dir
        self._cli = OpenShellCli(gateway=settings.gateway)
        self._uid, self._gid = os.getuid(), os.getgid()
        self._read_only: tuple[Path, ...] = ()
        self._gpus: GpuRequest = settings.gpus
        self._states: dict[str, tuple[AgentState, str | None]] = {name: ("host", None) for name in agents}
        self._created: set[str] = set()
        self._checks: dict[str, asyncio.Task[str | None]] = {}
        self._recovering: dict[str, str] = {}
        self._recovery_errors: dict[str, str] = {}
        self._closing = False
        # OpenShell's supervisor reaches the API on the host's loopback address, so a sandbox can reach only an
        # API that listens there.
        self._api_port = api_port
        self._api_on_loopback = api_host in _LOOPBACK_HOSTS
        self._work_tree = work_tree(project_root)

    @classmethod
    def from_config(
        cls,
        config: SandboxConfig,
        *,
        subagents: Mapping[str, ACPBackendConfig],
        api: APIConfig,
        project_root: Path,
        state_dir: Path,
        session_options: Mapping[str, SessionOptions],
        session_root: Path,
    ) -> SandboxService:
        """Build the service for the ACP ``subagents``, whose stages' session options decide their mounts."""
        agents: dict[str, SandboxedAgent] = {}
        for name, subagent in subagents.items():
            stage = session_options.get(name) or SessionOptions()
            agents[name] = SandboxedAgent(
                type=subagent.type,
                env=tuple(subagent.env),
                model_hosts=tuple(subagent.model_hosts),
                writes=not stage.read_only,
                judge_endpoint=stage.arena_mcp == "judge",
                # The runner keeps an isolated subagent's session directories in <session_root>/<subagent>.
                session_root=Path(os.path.realpath(session_root / name)) if stage.isolated else None,
            )
        return cls(
            settings=config,
            agents=agents,
            project_root=project_root,
            state_dir=state_dir,
            api_host=api.host,
            api_port=api.port,
        )

    @property
    def judge_url(self) -> str | None:
        """Return the judge endpoint's URL as a sandboxed judge reaches it, or None when no judge is sandboxed."""
        sandboxed = any(
            agent.judge_endpoint and self._states[name][0] == "sandbox" for name, agent in self._agents.items()
        )
        return judge_url(self._api_port) if sandboxed else None

    def executors(self) -> dict[str, ProcessExecutor]:
        """Return an executor for each subagent that does not run on the host: in its sandbox, or refusing."""
        executors: dict[str, ProcessExecutor] = {}
        for name, (state, reason) in self._states.items():
            if state == "sandbox":
                executors[name] = partial(self._exec, name)
            elif state == "refused":
                executors[name] = partial(_refuse, reason or "unknown reason")
        return executors

    def summary(self) -> dict[str, object]:
        """Return where each ACP subagent runs: in its sandbox, on the host, or refused, with any reason."""
        agents = [{"name": name, "state": state, "reason": reason} for name, (state, reason) in self._states.items()]
        return {"agents": agents}

    async def status(self) -> dict[str, object]:
        """Report live worker availability without attempting recovery."""
        async def worker(name: str, state: AgentState, reason: str | None) -> dict[str, object]:
            if state == "sandbox":
                reason = await self._worker_problem(name)
                if reason is not None:
                    reason = f"{reason}. {_RECOVERY_HINT}"
            ready = state == "host" or (state == "sandbox" and reason is None)
            return {"name": name, "state": state, "ready": ready, "reason": reason}

        agents = await asyncio.gather(*(worker(name, *state) for name, state in self._states.items()))
        return {"agents": agents, "ready": all(agent["ready"] for agent in agents)}

    async def _worker_problem(self, name: str) -> str | None:
        if name in self._recovering:
            return self._recovering[name]
        reason, replace = await self._probe(sandbox_name(self._project, name))
        if replace and (error := self._recovery_errors.get(name)) is not None:
            reason = f"{reason}. {error}"
        return self._recovering.get(name) or reason

    async def ensure_ready(self, name: str) -> None:
        """Admit sandboxed work after a live check, sharing any repair with concurrent callers."""
        state, reason = self._states.get(name, ("host", None))
        if state == "host":
            return
        if state == "refused":
            raise SandboxRefusedError(f"OpenShell sandbox unavailable ({reason}). Fix the cause and restart Arena.")
        if self._closing:
            raise SandboxRefusedError("Arena is stopping its OpenShell sandboxes.")

        check = self._checks.get(name)
        if check is None or check.done():
            check = self._checks[name] = asyncio.create_task(self._check_and_recover(name))
        done, _ = await asyncio.wait({check}, timeout=ADMISSION_TIMEOUT_SECONDS)
        if check.cancelled():
            raise SandboxRefusedError("Arena is stopping its OpenShell sandboxes.")
        reason = check.result() if done else self._recovering.get(name, "Checking the OpenShell sandbox")
        if reason is not None:
            raise SandboxRefusedError(f"{reason}. {_RECOVERY_HINT}")

    async def _probe(self, sandbox: str) -> tuple[str | None, bool]:
        """Return the reason a sandbox is unready and whether Arena can safely try to replace it."""
        try:
            async with asyncio.timeout(STATUS_TIMEOUT_SECONDS):
                info = await self._cli.sandbox_get(sandbox)
        except TimeoutError:
            return f"OpenShell did not report the phase of sandbox {sandbox} in time", False
        except (CliError, OSError) as exc:
            return f"OpenShell could not check sandbox {sandbox} ({exc})", False
        if info is None:
            return f"OpenShell sandbox {sandbox} is missing", True
        if not self._is_ours(info):
            return f"OpenShell sandbox {sandbox} exists without this project's labels", False
        phase = _phase(info)
        if phase == _READY:
            return None, False
        return f"OpenShell sandbox {sandbox} is not ready (phase: {info.phase or 'unknown'})", phase in _FAILED

    async def _check_and_recover(self, name: str) -> str | None:
        sandbox = sandbox_name(self._project, name)
        reason, replace = await self._probe(sandbox)
        if not replace:
            if reason is None:
                self._recovery_errors.pop(name, None)
            return reason
        self._recovery_errors.pop(name, None)
        self._recovering[name] = f"{reason}. Arena is recovering the sandbox"
        try:
            await self._create(name, self._agents[name], sandbox, recovering=True)
        except SandboxUnavailable as exc:
            _LOGGER.warning("Unable to recover the %s agent's OpenShell sandbox: %s", name, exc)
            failure = f"OpenShell sandbox recovery failed ({exc})"
            self._recovery_errors[name] = failure
            return f"{reason}. {failure}"
        finally:
            self._recovering.pop(name, None)
        _LOGGER.info("Recovered the %s agent's OpenShell sandbox %s.", name, sandbox)
        return None

    async def start_all(self) -> None:
        """Create each ACP subagent's sandbox and wait until it is ready, or decide where the subagent runs instead."""
        if self._settings.enable is False or not self._agents:
            return
        if shutil.which(EXECUTABLE) is None:
            if self._settings.enable is not True:
                _LOGGER.info("OpenShell is not installed; developer and judge agents run on the host.")
                return
            for name in self._agents:
                self._unavailable(name, "the openshell CLI is not on PATH")
            return
        root = self._work_tree
        self._read_only = interpreter_paths(self._project_root, root)
        try:
            self._gpus = await asyncio.to_thread(available_gpus, self._settings.gpus, self._device_dir)
        except ValueError as exc:
            for name in self._agents:
                self._states[name] = ("refused", str(exc))
                _LOGGER.warning("The %s agent's GPU request cannot be satisfied (%s); its runs are refused.", name, exc)
            return
        await asyncio.gather(*(self._start_agent(name, agent) for name, agent in self._agents.items()))

    async def stop_all(self) -> None:
        """Request deletion of the sandboxes this service created, within a short bound."""
        self._closing = True
        checks = list(self._checks.values())
        for check in checks:
            check.cancel()
        await asyncio.gather(*checks, return_exceptions=True)
        self._checks.clear()
        names = sorted(self._created)
        self._created.clear()
        try:
            async with asyncio.timeout(CLOSE_TIMEOUT_SECONDS):
                await asyncio.gather(*(self._delete_owned(name) for name in names))
        except TimeoutError:
            _LOGGER.warning("OpenShell did not confirm deleting %s; the next start replaces them.", ", ".join(names))

    def _unavailable(self, name: str, reason: str) -> None:
        """Record that a subagent has no sandbox: its runs are refused under ``true``, and run on the host otherwise."""
        if self._settings.enable is True:
            self._states[name] = ("refused", reason)
            _LOGGER.warning("The %s agent's OpenShell sandbox is unavailable (%s); its runs are refused.", name, reason)
            return
        self._states[name] = ("host", reason)
        _LOGGER.warning(
            "The %s agent runs on the host without a sandbox: its OpenShell sandbox is unavailable (%s).", name, reason,
        )

    async def _start_agent(self, name: str, agent: SandboxedAgent) -> None:
        """Create one subagent's sandbox and record where the subagent runs."""
        sandbox = sandbox_name(self._project, name)
        try:
            await self._create(name, agent, sandbox)
        except SandboxUnavailable as exc:
            self._unavailable(name, str(exc))
            return
        self._states[name] = ("sandbox", None)
        _LOGGER.info(
            "The %s agent runs in OpenShell sandbox %s (image: %s, GPUs: %s).",
            name,
            sandbox,
            self._settings.image,
            self._gpus,
        )
        self._warn_credentials(name, agent, sandbox)

    async def _create(self, name: str, agent: SandboxedAgent, sandbox: str, *, recovering: bool = False) -> None:
        """Create and wait for a sandbox, replacing leftovers at startup or failed sandboxes during recovery."""
        creating = False
        try:
            current = await self._cli.sandbox_get(sandbox)
            if current is not None:
                if not self._is_ours(current):
                    raise SandboxUnavailable(f"a sandbox named {sandbox} exists without this project's labels")
                if recovering:
                    phase = _phase(current)
                    if phase == _READY:
                        return
                    if phase not in _FAILED:
                        raise SandboxUnavailable(f"sandbox {sandbox} changed to phase {current.phase or 'unknown'}")
                await self._delete_and_wait(sandbox)
            self._created.discard(sandbox)
            spec = await self._prepare(name, agent, sandbox)
            # Recorded first, so that shutdown deletes a sandbox whose creation was interrupted.
            self._created.add(sandbox)
            creating = True
            await self._cli.sandbox_create(spec)
            await self._wait_ready(sandbox)
        except (SandboxUnavailable, CliError, VolumeError, OSError, ValueError) as exc:
            if creating:
                await self._delete_owned(sandbox)
            if isinstance(exc, SandboxUnavailable):
                raise
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            raise SandboxUnavailable(reason) from None

    async def _prepare(self, name: str, agent: SandboxedAgent, sandbox: str) -> SandboxCreateSpec:
        """Prepare the directories, policy file, and home volume for one sandbox, and return its create spec."""
        home = Path.home().resolve()
        root = self._work_tree.resolve()
        if root == home or home.is_relative_to(root):
            raise SandboxUnavailable("the project contains the home directory, which a sandbox must not see")
        if agent.judge_endpoint and not self._api_on_loopback:
            raise SandboxUnavailable("the API does not listen on 127.0.0.1, where a sandbox reaches it")
        writable: list[Path] = []
        if agent.writes:
            for directory in (self._project_root / child for child in WRITABLE_DIRECTORIES):
                directory.mkdir(exist_ok=True)
                writable.append(directory)
            writable += [path for path in (self._project_root / name for name in ENVIRONMENT_PATHS) if path.exists()]
        if agent.session_root is not None:
            agent.session_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            writable.append(agent.session_root)
        secrets_path = self._project_root / "evaluation" / "secrets"
        protected_targets = ((root / ".git").resolve(), secrets_path.resolve())
        for path in writable:
            target = path.resolve()
            if any(
                target == protected
                or target.is_relative_to(protected)
                or protected.is_relative_to(target)
                for protected in protected_targets
            ):
                raise SandboxUnavailable("a writable sandbox mount overlaps a sandbox-excluded path")
        excluded = [root / ".git", secrets_path, *writable]
        read_only = (*work_tree_mounts(root, excluded_paths=excluded), *self._read_only)
        read_write = [AGENT_HOME, *(str(path) for path in writable)]
        # Built before the volume, so that a refusal such as running as root leaves nothing behind.
        policy = build_policy(
            read_only=[str(path) for path in read_only],
            read_write=read_write,
            model_hosts=MODEL_HOSTS.get(agent.type, ()),
            endpoints=[sandbox_endpoint(spec) for spec in dict.fromkeys((*agent.model_hosts, *self._settings.hosts))],
            model_websockets=MODEL_WEBSOCKETS.get(agent.type, ()),
            judge_port=self._api_port if agent.judge_endpoint else None,
            uid=self._uid,
            gid=self._gid,
        )
        policy_file = self._state_dir / "sandbox-policies" / f"{name}.yaml"
        _write_private(policy_file, policy)
        volume = volume_name(self._project, name)
        labels = {PROJECT_LABEL: self._project, SUBAGENT_LABEL: name}
        await ensure_volume(volume, self._home(name), labels)
        mounts = [Mount("bind", str(path), str(path), read_only=True) for path in read_only]
        mounts += [Mount("bind", str(path), str(path), read_only=False) for path in writable]
        mounts.append(Mount("volume", volume, AGENT_HOME, read_only=False))
        return SandboxCreateSpec(
            name=sandbox,
            image=self._settings.image,
            policy_file=policy_file,
            labels=sandbox_labels(project=self._project, subagent=name),
            gpu=gpu_flags(self._gpus),
            mounts=tuple(mounts),
            providers=tuple(self._settings.providers),
            command=MAIN_COMMAND,
        )

    async def _exec(
        self,
        name: str,
        program: str,
        *args: str,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        **kwargs: Any,
    ) -> aio_subprocess.Process:
        """Start ``program`` in the subagent's sandbox, as ``asyncio.create_subprocess_exec`` starts it on the host.

        ``cwd`` keeps its path, since the sandbox mounts project directories at
        their host paths. Of ``env``, only the subagent's configured names reach
        the sandbox, through a file in its home that the command loads first;
        the rest of the host environment does not.
        """
        # A queued run may acquire execution capacity after its sandbox stops.
        await self.ensure_ready(name)
        names = {*self._agents[name].env, *_FORWARDED_ENV}
        values = {key: value for key, value in (env or {}).items() if key in names}
        _write_env(self._home(name), _env_script(values))
        argv = self._cli.sandbox_exec_argv(
            name=sandbox_name(self._project, name),
            workdir=str(cwd or self._project_root),
            env=_sandbox_env(),
            command=["sh", "-c", _LOAD_ENV, "sh", program, *args],
        )
        return await asyncio.create_subprocess_exec(*argv, env=_cli_env(), **kwargs)

    def _home(self, name: str) -> Path:
        """Return the host directory behind the subagent's home volume."""
        return self._state_dir / "homes" / name

    async def _wait_ready(self, name: str) -> None:
        """Poll until the sandbox is ready; raise ``SandboxUnavailable`` when it stops or takes too long."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + READY_TIMEOUT_SECONDS
        while True:
            phase = _phase(await self._cli.sandbox_get(name))
            if phase == _READY:
                return
            if phase is not None and phase not in _STARTING:
                raise SandboxUnavailable(f"sandbox {name} is {phase}")
            if loop.time() >= deadline:
                raise SandboxUnavailable(f"sandbox {name} was not ready within {READY_TIMEOUT_SECONDS:g} seconds")
            await asyncio.sleep(POLL_SECONDS)

    async def _delete_and_wait(self, name: str) -> None:
        """Delete a sandbox and wait until the gateway no longer reports it."""
        await self._cli.sandbox_delete(name)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + ABSENCE_TIMEOUT_SECONDS
        while await self._cli.sandbox_get(name) is not None:
            if loop.time() >= deadline:
                raise SandboxUnavailable(f"sandbox {name} could not be removed")
            await asyncio.sleep(POLL_SECONDS)

    async def _delete_owned(self, name: str) -> None:
        """Clean up a sandbox only while it still has this project's labels."""
        try:
            info = await self._cli.sandbox_get(name)
            if info is not None and self._is_ours(info):
                await self._cli.sandbox_delete(name)
        except (CliError, OSError) as exc:
            _LOGGER.warning("Unable to delete OpenShell sandbox %s: %s.", name, exc)
        else:
            self._created.discard(name)

    def _is_ours(self, info: SandboxInfo) -> bool:
        """Return whether a sandbox carries this project's labels."""
        return info.labels.get(MANAGED_LABEL) == "true" and info.labels.get(PROJECT_LABEL) == self._project

    def _warn_credentials(self, name: str, agent: SandboxedAgent, sandbox: str) -> None:
        """Say how to sign the agent in when nothing gives it credentials, since host logins do not reach it."""
        if self._settings.providers or any(os.environ.get(key) for key in agent.env):
            return
        _LOGGER.warning(
            "The %s agent's OpenShell sandbox %s has no providers (sandbox.providers) and none of its env "
            "variables are set, and host logins do not reach it; unless it is signed in inside the sandbox, its "
            "model calls fail. To sign in once, run: inventory-arena sandbox login %s",
            name,
            sandbox,
            name,
        )


def login_argv(settings: SandboxConfig, project_root: Path, name: str, agent_type: str) -> list[str]:
    """Return the argv that signs a subagent in inside its running sandbox, on the user's terminal.

    The login is saved in the agent's home volume, so it outlasts the sandbox.
    Agents without a known login command get a shell in their sandbox instead.
    """
    return OpenShellCli(gateway=settings.gateway).sandbox_exec_argv(
        name=sandbox_name(project_digest(project_root), name),
        workdir=AGENT_HOME,
        env=_sandbox_env(),
        command=LOGIN_COMMANDS.get(agent_type, _LOGIN_SHELL),
        tty=True,
    )


async def _refuse(reason: str, *_args: object, **_kwargs: object) -> aio_subprocess.Process:
    """Refuse to start a process for a subagent whose required sandbox is unavailable."""
    raise SandboxRefusedError(f"OpenShell sandbox unavailable ({reason}). {_REFUSAL_HINT}")


def _cli_env() -> dict[str, str]:
    """Return the environment for the local openshell process: what it needs to find its gateway."""
    selected = {
        key: value
        for key, value in os.environ.items()
        if key in _CLI_ENV_NAMES or key.startswith(_CLI_ENV_PREFIXES)
    }
    return selected | {"OPENSHELL_COLOR": "never"}


def _phase(info: SandboxInfo | None) -> str | None:
    return info.phase.lower() if info is not None and info.phase is not None else None


def _sandbox_env() -> list[tuple[str, str]]:
    """Return Arena's fixed, non-secret environment for a process in a sandbox."""
    user = _user()
    return sorted({**_SANDBOX_ENV, "USER": user, "LOGNAME": user}.items())


def _env_script(values: Mapping[str, str]) -> str:
    """Return a shell script that exports ``values``; names that are not shell variables are left out."""
    exported = sorted((key, value) for key, value in values.items() if ENV_KEY_PATTERN.fullmatch(key))
    return "".join(f"export {key}={shlex.quote(value)}\n" for key, value in exported)


def _user() -> str:
    """Return the host user's name, which sandboxed processes see as USER and LOGNAME."""
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return "arena"


def _write_env(home: Path, text: str) -> None:
    """Write the env file in the agent's home, readable only by the user, without following any link the agent made.

    The agent can write its home, so every step opens the next directory relative to the last one and refuses a
    symbolic link; a link the agent planted cannot send the file, or its secrets, elsewhere on the host.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    home_fd = os.open(home, flags)
    try:
        with contextlib.suppress(FileExistsError):
            os.mkdir(_ENV_DIR, 0o700, dir_fd=home_fd)
        directory = os.open(_ENV_DIR, flags, dir_fd=home_fd)
    finally:
        os.close(home_fd)
    try:
        temporary = f".{_ENV_FILE}.tmp"
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)
        descriptor = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, _ENV_FILE, src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        os.close(directory)


def _write_private(path: Path, text: str) -> None:
    """Write a file that only the user can read, replacing any earlier version."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, path)
