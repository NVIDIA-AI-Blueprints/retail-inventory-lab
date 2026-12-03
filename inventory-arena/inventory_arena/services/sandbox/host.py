# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find the host directories that Arena's sandboxes mount. Nothing here writes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

_VENV: Final = ".venv"


def work_tree(project_root: Path) -> Path:
    """Return the git work tree that holds the project, or the project itself.

    The project's environment may depend on code beside it in the same
    repository, such as an editable package, so the whole work tree is mounted
    read-only when there is one. The search stops below the user's home
    directory and the filesystem root, so neither is ever mounted.
    """
    home = Path.home().resolve()
    project_root = project_root.resolve()
    for candidate in (project_root, *project_root.parents):
        if candidate == home or home.is_relative_to(candidate):
            break
        if _is_git_directory(candidate / ".git"):
            return candidate
    return project_root


def _is_git_directory(marker: Path) -> bool:
    """Return whether ``marker`` is a git directory, or a worktree's file that points to one."""
    if marker.is_dir():
        return (marker / "HEAD").is_file()
    try:
        return marker.is_file() and marker.read_text(encoding="utf-8").startswith("gitdir:")
    except OSError:
        return False


def interpreter_paths(project_root: Path, mounted: Path) -> tuple[Path, ...]:
    """Return the installations of the project venv's interpreter that a sandbox must read.

    A venv links to an interpreter installed elsewhere, often under the user's
    home directory, which a sandbox does not otherwise see. Each directory on the
    venv's interpreter link chain, and the venv's ``home``, names a candidate
    installation: the directory above its ``bin``. A candidate is mounted only when
    it is a real Python installation (it has ``lib/python3.*``) under the home
    directory, and never when it is the home directory, ``~/.local``, or above them,
    so no other files of the user's are exposed. System interpreters are left to the image.
    """
    venv = project_root / _VENV
    bin_dirs: list[Path] = []
    try:
        for line in (venv / "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "home" and value.strip():
                bin_dirs.append(Path(value.strip()))
    except OSError:
        return ()
    link = venv / "bin" / "python"
    for _ in range(8):
        try:
            target = Path(os.readlink(link))
        except OSError:
            break
        link = target if target.is_absolute() else link.parent / target
        bin_dirs.append(link.parent)
    home = Path.home().resolve()
    forbidden = {home, home / ".local"}
    paths: list[Path] = []
    for bin_dir in bin_dirs:
        install = bin_dir.parent if bin_dir.name == "bin" else bin_dir
        real = install.resolve()
        usable = (
            real.is_relative_to(home)
            and not real.is_relative_to(mounted.resolve())
            and not any(candidate in forbidden or home.is_relative_to(candidate) for candidate in (install, real))
            and any((real / "lib").glob("python3*"))
        )
        if usable and install not in paths:
            paths.append(install)
    return tuple(paths)
