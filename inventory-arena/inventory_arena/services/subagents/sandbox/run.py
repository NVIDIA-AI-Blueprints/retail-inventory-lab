# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host inputs and sandbox identity of one sandboxed run.

A developer run mounts its checkout read-only, its run and source directories
read-write, and its retained state directory at the adapter's container path.
A judge run mounts the checkout read-only and a fresh, empty state directory.
Both get a scratch directory read-write, which is also the judge's working
directory. The sandbox's environment is only the pairs built here: the
adapter's state variable, the mode, ``TMPDIR`` and ``SQLITE_TMPDIR`` pointing at
scratch, and ``HOME`` pointing at scratch too, so dotfiles never land in the
retained state. The developer's state directory is never deleted here; the
judge's state and the scratch directories are removed once the sandbox is
verified gone.

A developer's retained state directory is created with mode 0700 if missing. Anything
else at its path is renamed aside to a ``.quarantine-<UTC timestamp>`` sibling and a
fresh directory takes its place; nothing is deleted. The runner resumes the
developer's previous thread only when this directory already holds files.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path

from ..backends.protocol import SubagentBackend
from ..models import SubagentJob
from .decision import REASON_SETUP_FAILED
from .errors import SandboxEnvironmentError, SandboxRunPathsError
from .gpus import gpu_device_paths, gpu_flags
from .lifecycle import create_ready_sandbox, delete_and_verify
from .mounts import MountError, MountRequest, Role, plan_mounts
from .openshell import OpenShellCli, SandboxCreateSpec, sandbox_labels, sandbox_name
from .policy import build_policy, listener_url
from .settings import SandboxLaunch, SandboxSettings

_SEGMENT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_LOGGER = logging.getLogger(__name__)


class SandboxRun:
    """Prepare, create, and tear down the sandbox of one run, and hold the run's agent backend."""

    def __init__(
        self,
        *,
        job: SubagentJob,
        settings: SandboxSettings,
        workspace_root: Path,
        cli: OpenShellCli,
    ) -> None:
        self.run_id: str = job.run_id
        self.subagent: str = job.subagent
        self.role: Role = "judge" if job.session.isolated else "developer"
        self._metadata: dict[str, object] = dict(job.launch_metadata)
        self._settings: SandboxSettings = settings
        self._workspace_root: Path = workspace_root
        self._cli: OpenShellCli = cli
        self.name: str = ""
        self.creation_started: bool = False
        self.workdir: str = ""
        # The run's own agent backend, built after the sandbox exists and closed when the run ends.
        self.backend: SubagentBackend | None = None
        self._env: tuple[tuple[str, str], ...] = ()
        self._spec: SandboxCreateSpec | None = None
        self._scratch: Path | None = None
        self._judge_state: Path | None = None
        self._policy_file: Path | None = None
        self._retained_session: bool = False

    @property
    def has_retained_session(self) -> bool:
        """Return whether a developer's retained state directory already holds files from an earlier run."""
        return self._retained_session

    def prepare(self) -> None:
        """Validate the run's inputs and plan its mounts, policy and labels; creates only local directories.

        Raises ``SandboxRunPathsError`` when the run's own directories are invalid,
        and ``SandboxEnvironmentError`` for any other failure before creation.
        """
        settings = self._settings
        agent = settings.agents.get(self.subagent)
        if settings.image is None or not settings.providers or agent is None or agent.container_path is None:
            raise SandboxEnvironmentError(REASON_SETUP_FAILED)
        if self.role == "judge" and settings.listener is None:
            raise SandboxEnvironmentError(REASON_SETUP_FAILED)
        try:
            self.name = sandbox_name(settings.project, self.run_id)
            labels = sandbox_labels(project=settings.project, subagent=self.subagent, run_id=self.run_id)
            gpu = gpu_flags(settings.gpus)
            scratch = settings.state_root / "scratch" / self.run_id
            # Recorded before anything is created, so a failure below still removes what was made.
            self._scratch = scratch
            state_dir, run_dir, src_dir = self._state_and_run_dirs()
            _make_private_dir(settings.state_root)
            _make_private_dir(scratch)
            if self.role == "judge":
                # A fresh state directory: it must not exist yet, so a reused run ID fails here.
                state_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                state_dir.mkdir(mode=0o700)
                # Only a directory this run created is removed later.
                self._judge_state = state_dir
            else:
                _prepare_retained_dir(state_dir)
                self._retained_session = any(state_dir.iterdir())
        except SandboxRunPathsError:
            raise
        except (OSError, ValueError) as exc:
            raise SandboxEnvironmentError(REASON_SETUP_FAILED) from exc

        try:
            plan = plan_mounts(
                MountRequest(
                    checkout_root=self._workspace_root,
                    role=self.role,
                    scratch_dir=scratch,
                    state_dir=state_dir,
                    state_container_path=agent.container_path,
                    run_dir=run_dir,
                    src_dir=src_dir,
                )
            )
        except MountError as exc:
            if exc.code == "run_paths_invalid":
                raise SandboxRunPathsError() from exc
            raise SandboxEnvironmentError(REASON_SETUP_FAILED) from exc

        try:
            policy = build_policy(
                role=self.role,
                mounts=plan.mounts,
                providers=settings.providers,
                listener=settings.listener if self.role == "judge" else None,
                uid=os.getuid(),
                gid=os.getgid(),
                device_paths=gpu_device_paths(settings.device_dir) if settings.gpus != "none" else (),
            )
            policy_file = _write_policy(settings.state_root, self.name, policy.text)
        except (OSError, ValueError) as exc:
            raise SandboxEnvironmentError(REASON_SETUP_FAILED) from exc

        self._env = (*plan.env, ("HOME", str(scratch)))
        self._policy_file = policy_file
        self.workdir = str(scratch if self.role == "judge" else self._workspace_root)
        self._spec = SandboxCreateSpec(
            name=self.name,
            image=settings.image,
            policy_file=policy_file,
            labels=labels,
            gpu=gpu,
            mounts=plan.mounts,
            providers=settings.providers,
        )

    async def create(self) -> None:
        """Create the sandbox and wait until it is ready; the policy file is removed afterwards either way."""
        if self._spec is None:
            raise RuntimeError("the sandbox must be prepared before it is created")
        self.creation_started = True
        try:
            await create_ready_sandbox(self._cli, self._spec)
        finally:
            if self._policy_file is not None:
                self._policy_file.unlink(missing_ok=True)

    def launch(self) -> SandboxLaunch:
        """Return what the backend factory needs to start the adapter inside this sandbox."""
        return SandboxLaunch(
            run_id=self.run_id,
            subagent=self.subagent,
            sandbox_name=self.name,
            workdir=self.workdir,
            env=self._env,
            gateway=self._settings.gateway,
        )

    def endpoint_url(self, endpoint: str) -> str:
        """Return the URL a sandboxed agent uses for an Arena MCP endpoint; only the judge endpoint exists."""
        if endpoint != "judge" or self._settings.listener is None:
            raise RuntimeError(f"Arena's {endpoint} MCP endpoint is not reachable from a sandbox.")
        return listener_url(self._settings.listener)

    async def delete(self) -> None:
        """Delete the sandbox and verify that it is gone; a sandbox never created needs nothing."""
        if self.creation_started:
            await delete_and_verify(self._cli, self.name)

    def remove_local(self) -> None:
        """Remove the run's scratch directory, its policy file, and, for a judge, its state directory.

        A developer's retained state is kept.
        """
        for path in (self._scratch, self._judge_state):
            if path is not None:
                shutil.rmtree(path, ignore_errors=True)
        if self._policy_file is not None:
            self._policy_file.unlink(missing_ok=True)

    def _state_and_run_dirs(self) -> tuple[Path, Path | None, Path | None]:
        """Return the state directory and, for a developer, its run and source directories."""
        root = self._settings.state_root
        if self.role == "judge":
            return root / "judge-state" / self.run_id, None, None
        experiment = str(self._metadata.get("experiment_id", ""))
        if not _is_segment(experiment):
            raise SandboxRunPathsError()
        if not _is_segment(self.subagent):
            raise SandboxEnvironmentError(REASON_SETUP_FAILED)
        run_dir = self._path_metadata("run_dir")
        src_dir = self._path_metadata("src_dir")
        return self._settings.retained_state_root() / self.subagent / experiment, run_dir, src_dir

    def _path_metadata(self, key: str) -> Path | None:
        """Return a job's run or source directory as an absolute path under the checkout, or None when absent."""
        value = self._metadata.get(key)
        if not isinstance(value, str) or not value:
            return None
        path = Path(value)
        return path if path.is_absolute() else self._workspace_root / path


def _is_segment(value: str) -> bool:
    """Return whether a value is one safe path segment, such as an experiment ID."""
    return _SEGMENT_PATTERN.fullmatch(value) is not None


def _make_private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)


def _prepare_retained_dir(path: Path) -> None:
    """Create a retained state directory, or rename aside whatever non-directory occupies its path.

    A plain directory is kept as it is. A file, a symbolic link, or any other entry is
    renamed to a ``.quarantine-<UTC timestamp>`` sibling, so its contents survive for
    inspection, and a fresh directory is created in its place.
    """
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and not stat.S_ISDIR(mode):
        target = _quarantine_path(path)
        os.rename(path, target)
        _LOGGER.warning("Moved a non-directory at a developer state path aside to %s.", target)
    _make_private_dir(path)


def _quarantine_path(path: Path) -> Path:
    """Return an unused sibling name for a quarantined entry, stamped with the current UTC time."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = path.with_name(f"{path.name}.quarantine-{stamp}")
    index = 1
    while os.path.lexists(candidate):
        candidate = path.with_name(f"{path.name}.quarantine-{stamp}-{index}")
        index += 1
    return candidate


def _write_policy(state_root: Path, name: str, text: str) -> Path:
    """Write the generated policy to a private file for the create call and return its path."""
    directory = state_root / "policies"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        _ = file.write(text)
    return path
