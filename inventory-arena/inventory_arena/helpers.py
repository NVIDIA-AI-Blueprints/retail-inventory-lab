# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""General helpers shared across Inventory Agent components."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TypeVar, cast

_Key = TypeVar("_Key")


def resolve_project_path(root: Path, path: Path | str) -> Path:
    """Resolve a project path, rejecting traversal and symlink escapes."""
    root = root.expanduser().resolve()
    resolved = (root / Path(path).expanduser()).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path {path} is outside the project root {root}")
    return resolved


def nested_get(dict_obj: Mapping[_Key, object] | None, keys: tuple[_Key, ...]) -> object | None:
    """Return a nested dictionary value or None when the path is absent."""
    return _nested_get(dict_obj, keys, keys)


def _nested_get(dict_obj: object | None, keys: tuple[_Key, ...], lookup_keys: tuple[_Key, ...]) -> object | None:
    """Recursively return a nested dictionary value."""
    if dict_obj is None:
        return None
    if not keys:
        return dict_obj
    if not isinstance(dict_obj, Mapping):
        nested_keys = lookup_keys[: len(lookup_keys) - len(keys)]
        nested_path = ".".join(str(key) for key in nested_keys)
        lookup_path = ".".join(str(key) for key in lookup_keys)
        raise ValueError(f"nested value at {nested_path} is not a dict as expected while looking for {lookup_path}")
    nested_dict = cast(Mapping[_Key, object], dict_obj)
    return _nested_get(nested_dict.get(keys[0]), keys[1:], lookup_keys)


def tool_response_json(value: object) -> str:
    """Serialize a tool response as stable JSON."""
    return json.dumps(value, indent=2, sort_keys=True)
