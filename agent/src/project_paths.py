# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalize portable artifact paths and confine filesystem access to a project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Resolve relative and absolute input paths against one project root."""

    root: Path

    def resolve(self, path: Path | str) -> Path:
        """Resolve a project path, rejecting traversal and symlink escapes."""
        root = self.root.expanduser().resolve()
        candidate = Path(path).expanduser()
        resolved = (root / candidate).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Path {path} is outside the project root {root}")
        return resolved

    def relative(self, path: Path | str) -> Path:
        """Return the canonical project-relative form of an input path."""
        return self.resolve(path).relative_to(self.root.expanduser().resolve())
