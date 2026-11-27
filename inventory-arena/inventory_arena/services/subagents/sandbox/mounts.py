# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mount plans for one sandboxed agent run.

A plan lists the host directories a sandbox may see and the identical absolute
path each one appears at inside it. Every source is checked with ``lstat``
component by component, so a symbolic link anywhere on the path refuses the
run. The checkout is always read-only. Developer runs get their run and source
directories read-write; both roles get a scratch directory and their state
directory read-write, and the judge's state directory must be empty.

Evidence: the plan records local probes on OpenShell 0.1.8 with the Docker driver
for a read-only checkout with writable children. This module's tests do not run
a gateway. Unverified here: that the state directory mounted at its container
path is the one the adapter reads.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

Role = Literal["developer", "judge"]
MountErrorCode = Literal["mount_invalid", "run_paths_invalid"]

_RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Reserved by OpenShell for its own runtime; a mount may not overlap them.
RESERVED_TARGETS = (
    "/opt/openshell",
    "/etc/openshell",
    "/etc/openshell-tls",
    "/run/openshell",
    "/run/openshell-sidecar",
    "/run/netns",
    "/var/run/netns",
    "/.openshell",
)
SANDBOX_WORKSPACE = PurePosixPath("/sandbox")


class MountError(ValueError):
    """A sandbox mount cannot be planned safely.

    ``code`` is ``run_paths_invalid`` for one run's own run or source inputs and
    ``mount_invalid`` for the layout around them. Messages name the failing
    input and never print a rejected host path.
    """

    def __init__(self, code: MountErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class Mount:
    """One bind mount; the target is the identical absolute path unless it is the state directory."""

    source: Path
    target: Path
    read_only: bool


@dataclass(frozen=True, slots=True)
class MountRequest:
    """The host inputs of one run; run and source directories are required for developers."""

    checkout_root: Path
    role: Role
    scratch_dir: Path
    state_dir: Path
    state_container_path: str
    run_dir: Path | None = None
    src_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class MountPlan:
    """The mounts and the environment entries that point scratch storage into the sandbox."""

    mounts: tuple[Mount, ...]
    env: tuple[tuple[str, str], ...]


def plan_mounts(request: MountRequest) -> MountPlan:
    """Validate the run's paths and return the mounts for its role.

    Raises ``MountError`` on the first violated rule. Nothing is created or
    modified on the host.
    """
    root = request.checkout_root
    _check_absolute(root, "checkout root", "mount_invalid")
    _assert_real_directory(root, "checkout root", code="mount_invalid", owned=False)

    scratch = request.scratch_dir
    state = request.state_dir
    for path, label in ((scratch, "scratch directory"), (state, "state directory")):
        _check_absolute(path, label, "mount_invalid")
        _no_traversal(path, label, "mount_invalid")
        _assert_real_directory(path, label, code="mount_invalid", owned=True)
        if _overlaps(path, root):
            raise MountError("mount_invalid", f"The {label} must lie outside the checkout.")

    if request.role == "developer" and (request.run_dir is None or request.src_dir is None):
        raise MountError("run_paths_invalid", "A developer run needs its run and source directories.")
    run = _run_directory(request.run_dir, root, "runs", "run directory") if request.run_dir is not None else None
    src = _run_directory(request.src_dir, root, "src", "source directory") if request.src_dir is not None else None
    developer = request.role == "developer"

    writable: list[Path] = [scratch, state]
    if developer:
        assert run is not None and src is not None
        writable = [run, src, scratch, state]
    for index, path in enumerate(writable):
        if path == root or path in root.parents:
            raise MountError("mount_invalid", "A writable mount must not contain the checkout root.")
        for other in writable[index + 1 :]:
            if _overlaps(path, other):
                raise MountError("mount_invalid", "Writable mounts must not overlap each other.")

    state_target = _check_target(request.state_container_path, "state container path")
    identical = [root, scratch]
    if developer:
        assert run is not None and src is not None
        identical = [root, run, src, scratch]
    for path in identical:
        _check_target(str(path), "mount target")
    targets: list[PurePosixPath] = [*(PurePosixPath(str(path)) for path in identical), state_target]
    if len(set(targets)) != len(targets):
        raise MountError("mount_invalid", "Two mounts share a container path.")
    for target in targets[:-1]:
        if _overlaps(state_target, target):
            raise MountError("mount_invalid", "The state container path must not nest with another mount.")

    if request.role == "judge" and any(state.iterdir()):
        raise MountError("mount_invalid", "The judge state directory must be empty.")

    mounts: list[Mount] = [Mount(root, root, read_only=True)]
    if developer:
        assert run is not None and src is not None
        mounts.append(Mount(run, run, read_only=False))
        mounts.append(Mount(src, src, read_only=False))
    mounts.append(Mount(scratch, scratch, read_only=False))
    mounts.append(Mount(state, Path(request.state_container_path), read_only=False))
    env = (("TMPDIR", str(scratch)), ("SQLITE_TMPDIR", str(scratch)))
    return MountPlan(mounts=tuple(mounts), env=env)


def docker_driver_config(mounts: Sequence[Mount], cdi_devices: Sequence[str]) -> dict[str, object] | None:
    """Return the ``--driver-config-json`` object for mounts and CDI devices, or None when both are empty.

    Unverified: the docker driver keys (``mounts``, ``cdi_devices``) are taken from
    the 0.1.8 help and documentation, not from a gateway run.
    """
    docker: dict[str, object] = {}
    if mounts:
        docker["mounts"] = [
            {
                "type": "bind",
                "source": str(mount.source),
                "target": str(mount.target),
                "read_only": mount.read_only,
            }
            for mount in mounts
        ]
    if cdi_devices:
        docker["cdi_devices"] = list(cdi_devices)
    return {"docker": docker} if docker else None


def _run_directory(path: Path, root: Path, kind: str, label: str) -> Path:
    """Accept only <root>/<kind>/<name> for a real directory; symlinked aliases fail the walk."""
    _check_absolute(path, label, "run_paths_invalid")
    _no_traversal(path, label, "run_paths_invalid")
    if path.parent.name != kind or path.parent.parent != root or _RUN_NAME_PATTERN.fullmatch(path.name) is None:
        raise MountError(
            "run_paths_invalid",
            f"The {label} must be a directory named by one segment directly under the checkout's {kind}/ directory.",
        )
    _assert_real_directory(path, label, code="run_paths_invalid", owned=True)
    return path


def _check_absolute(path: Path, label: str, code: MountErrorCode) -> None:
    if not path.is_absolute():
        raise MountError(code, f"The {label} must be an absolute path.")


def _no_traversal(path: Path, label: str, code: MountErrorCode) -> None:
    if ".." in path.parts:
        raise MountError(code, f"The {label} must not contain '..'.")


def _assert_real_directory(path: Path, label: str, *, code: MountErrorCode, owned: bool) -> None:
    """Walk every component with lstat; refuse symbolic links, non-directories and foreign owners."""
    current = Path(path.anchor)
    try:
        info = os.lstat(current)
        for part in path.parts[1:]:
            current = current / part
            info = os.lstat(current)
            if stat.S_ISLNK(info.st_mode):
                raise MountError(code, f"The {label} contains a symbolic link.")
    except OSError:
        raise MountError(code, f"The {label} does not exist or cannot be read.") from None
    if not stat.S_ISDIR(info.st_mode):
        raise MountError(code, f"The {label} is not a directory.")
    if owned and info.st_uid != os.getuid():
        raise MountError(code, f"The {label} is not owned by the Arena user.")


def _check_target(target: str, label: str) -> PurePosixPath:
    """Validate a container path; the same rules apply to identical-path mounts.

    Unverified: whether OpenShell accepts every character this rejects, and how
    it matches reserved prefixes, is taken from the 0.1.8 documentation.
    """
    if not target.startswith("/") or target == "/":
        raise MountError("mount_invalid", f"The {label} must be an absolute path below /.")
    if ":" in target or any(ord(char) <= 32 or ord(char) == 127 for char in target):
        raise MountError("mount_invalid", f"The {label} contains a character that is not allowed.")
    path = PurePosixPath(target)
    if ".." in path.parts or str(path) != target:
        raise MountError("mount_invalid", f"The {label} must be normalized.")
    for reserved in RESERVED_TARGETS:
        if _overlaps(path, PurePosixPath(reserved)):
            raise MountError("mount_invalid", f"The {label} overlaps a path reserved by OpenShell.")
    # Mounts below the workspace are allowed; the workspace itself and its ancestors are not.
    if path == SANDBOX_WORKSPACE or path in SANDBOX_WORKSPACE.parents:
        raise MountError("mount_invalid", f"The {label} would replace or contain the sandbox workspace.")
    return path


def _overlaps(first: PurePosixPath | Path, second: PurePosixPath | Path) -> bool:
    return first == second or first in second.parents or second in first.parents
