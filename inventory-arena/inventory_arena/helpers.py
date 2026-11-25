# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""General helpers shared across Inventory Agent components."""

from __future__ import annotations

import json
from pathlib import Path


def resolve_project_path(root: Path, path: Path | str) -> Path:
    """Resolve a project path, rejecting traversal and symlink escapes."""
    root = root.expanduser().resolve()
    resolved = (root / Path(path).expanduser()).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path {path} is outside the project root {root}")
    return resolved


def tool_response_json(value: object) -> str:
    """Serialize a tool response as stable JSON."""
    return json.dumps(value, indent=2, sort_keys=True)
