# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Inventory Agent distribution metadata."""

from __future__ import annotations

import tomllib
from pathlib import Path


def test_console_script_is_inventory_arena() -> None:
    """Publish Arena under its package and command names."""
    package_root = Path(__file__).parents[1]
    project_data = tomllib.loads((package_root / "pyproject.toml").read_text(encoding="utf-8"))

    assert project_data["project"]["name"] == "inventory-arena"
    assert project_data["project"]["scripts"] == {"inventory-arena": "inventory_arena.cli:main"}


def test_setuptools_discovers_every_source_package() -> None:
    """Setuptools discovers each importable package from its actual layout."""
    package_root = Path(__file__).parents[1]
    source_root = package_root / "inventory_arena"
    project_data = tomllib.loads((package_root / "pyproject.toml").read_text(encoding="utf-8"))
    discovery = project_data["tool"]["setuptools"]["packages"]["find"]
    assert discovery == {"include": ["inventory_arena*"], "namespaces": False}
    assert (source_root / "__init__.py").is_file()
