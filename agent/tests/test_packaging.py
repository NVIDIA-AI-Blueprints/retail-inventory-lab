# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Inventory Agent distribution metadata."""

from __future__ import annotations

import tomllib
from pathlib import Path


def test_console_script_is_inventory_arena() -> None:
    """Publish the renamed executable while keeping the Python distribution stable."""
    package_root = Path(__file__).parents[1]
    project_data = tomllib.loads((package_root / "pyproject.toml").read_text(encoding="utf-8"))

    assert project_data["project"]["name"] == "inventory-agent"
    assert project_data["project"]["scripts"] == {"inventory-arena": "inventory_agent.cli:main"}


def test_setuptools_package_list_includes_every_source_package() -> None:
    """Every source package must be included in the explicitly configured wheel."""
    package_root = Path(__file__).parents[1]
    source_root = package_root / "src"

    # Translate each package directory from the physical src tree to its installed name.
    source_packages = {
        ".".join(("inventory_agent", *init_file.parent.relative_to(source_root).parts)).rstrip(".")
        for init_file in source_root.rglob("__init__.py")
        if "__pycache__" not in init_file.parts
    }

    # Keep the manual setuptools list complete as new subpackages are introduced.
    project_data = tomllib.loads((package_root / "pyproject.toml").read_text(encoding="utf-8"))
    configured_packages = set(project_data["tool"]["setuptools"]["packages"])
    assert configured_packages == source_packages
