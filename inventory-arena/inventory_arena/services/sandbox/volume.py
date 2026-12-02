# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Docker volume that holds a subagent's ``/sandbox`` (its home directory) across sandboxes.

Sandbox processes run as the host user, so their home must be writable by that
user. A plain named volume is owned by root, or by the image's user once Docker
copies the image's ``/sandbox`` into it. So Arena creates a local volume backed by
a directory it owns under the agent root. The directory holds a marker file and is
never empty, so Docker never copies image content into it or changes its owner.
Arena creates volumes on first use and never deletes them or their directories.

Unverified against a gateway: that OpenShell's Docker driver mounts this volume and
that resource admission accepts it with the attachable labels.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from .errors import VolumeError
from .openshell import CommandRunner, run_command

DOCKER: Final = "docker"
DOCKER_TIMEOUT_SECONDS: Final = 30.0
MARKER: Final = ".arena-volume"
_MARKER_TEXT: Final = "Arena keeps this directory as a sandbox's /sandbox volume. Do not delete it while Arena runs.\n"
# OpenShell's resource admission attaches only volumes with these labels.
ATTACHABLE_LABELS: Final[Mapping[str, str]] = {
    "openshell.ai/sandbox-attachable": "true",
    "openshell.ai/sandbox-attachable-workspace": "default",
}


def volume_name(project: str, subagent: str) -> str:
    """Return the subagent's volume name, which names the project and subagent."""
    return f"arena-{project}-{subagent}"


async def ensure_volume(
    name: str, directory: Path, labels: Mapping[str, str], *, runner: CommandRunner = run_command,
) -> None:
    """Create the volume, backed by ``directory``, unless it exists with that directory already.

    Raises ``VolumeError`` when the directory cannot be prepared, Docker cannot be
    run, or a volume of that name exists with another backing directory.
    """
    prepare_directory(directory)
    try:
        inspected = await runner([DOCKER, "volume", "inspect", name], timeout=DOCKER_TIMEOUT_SECONDS, env={})
    except FileNotFoundError:
        raise VolumeError("the docker command is not on PATH") from None
    if inspected.timed_out:
        raise VolumeError("docker did not answer in time")
    if inspected.returncode == 0:
        if not _is_arena_volume(inspected.stdout, directory, labels):
            raise VolumeError(f"Docker volume {name} exists but is not Arena's volume for {directory}")
        return
    argv = [DOCKER, "volume", "create", "--driver", "local"]
    argv += ["--opt", "type=none", "--opt", "o=bind", "--opt", f"device={directory}"]
    for key, value in {**ATTACHABLE_LABELS, **labels}.items():
        argv += ["--label", f"{key}={value}"]
    created = await runner([*argv, name], timeout=DOCKER_TIMEOUT_SECONDS, env={})
    if created.timed_out or created.returncode != 0:
        raise VolumeError(f"Docker could not create volume {name}")


def prepare_directory(directory: Path) -> None:
    """Create the private backing directory and its marker file, refusing symlinks and other owners.

    The marker is created relative to the directory's own descriptor, never by
    following a link that a sandbox could have left in its place.
    """
    try:
        directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.mkdir(mode=0o700, exist_ok=True)
        info = os.lstat(directory)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise VolumeError(f"{directory} is not a directory that this user owns")
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            marker = os.open(MARKER, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=descriptor)
        except FileExistsError:
            return
        finally:
            os.close(descriptor)
        with os.fdopen(marker, "w", encoding="utf-8") as handle:
            handle.write(_MARKER_TEXT)
    except OSError as exc:
        raise VolumeError(f"Arena could not prepare {directory}: {exc.strerror or exc}") from None


def _is_arena_volume(output: str, directory: Path, labels: Mapping[str, str]) -> bool:
    """Return whether ``docker volume inspect`` shows a local bind volume on the directory, with Arena's labels."""
    try:
        payload: object = json.loads(output)
    except ValueError:
        return False
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        return False
    volume = payload[0]
    options = volume.get("Options")
    found = volume.get("Labels")
    return (
        volume.get("Driver", "local") == "local"
        and isinstance(options, dict)
        and options.get("type") == "none"
        and options.get("o") == "bind"
        and options.get("device") == str(directory)
        and isinstance(found, dict)
        and all(found.get(key) == value for key, value in labels.items())
    )
