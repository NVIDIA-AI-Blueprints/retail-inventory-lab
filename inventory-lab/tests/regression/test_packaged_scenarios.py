# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for packaged scenario resources."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from importlib import resources
from pathlib import Path


def test_package_resources_contain_only_selected_catalog_bundles() -> None:
    root = resources.files("inventory_lab").joinpath("scenarios")
    names = {entry.name for entry in root.iterdir() if entry.is_dir()}
    assert names == {"constrained_economic_sku_classes"}
    for scenario_id in names:
        bundle = root.joinpath(scenario_id)
        assert bundle.joinpath("scenario.yaml").is_file()
        assert bundle.joinpath("graph", "compiled_graphs.csv").is_file()


def test_fresh_process_loads_resources_without_repository_configs(tmp_path: Path) -> None:
    source_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(source_root), environment.get("PYTHONPATH", "")]
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from inventory_lab.config import load_scenario_components; "
            "c = load_scenario_components('constrained_economic_sku_classes'); "
            "assert c.scenario.digest == 'f8ff8bb80f8623c290edb328648b1b113cd476ecc978fe523e0f3d0f446ec940'; "
            "assert c.graph.num_actions == 24000; "
            "assert c.graph.capacity_pools.cycle_length == 7",
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_built_wheel_installs_and_loads_all_scenarios(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[2]
    build_root = tmp_path / "project"
    shutil.copytree(project_root / "inventory_lab", build_root / "inventory_lab")
    shutil.copy2(project_root / "pyproject.toml", build_root / "pyproject.toml")
    shutil.copy2(project_root / "README.md", build_root / "README.md")
    wheel_dir = tmp_path / "wheels"
    environment = os.environ.copy()
    environment["UV_CACHE_DIR"] = str(tmp_path / "uv-cache")
    built = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(wheel_dir)],
        cwd=build_root,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    wheels = list(wheel_dir.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
    scenario_files = {name for name in names if name.startswith("inventory_lab/scenarios/")}
    assert {name.split("/")[2] for name in scenario_files} == {
        "catalog.yaml", "constrained_economic_sku_classes",
    }
    prefix = "inventory_lab/scenarios/constrained_economic_sku_classes/"
    assert prefix + "scenario.yaml" in names
    assert prefix + "README.md" in names
    assert len([name for name in scenario_files if name.endswith(".csv")]) == 6
    assert not any("tests/fixtures" in name for name in names)

    target = tmp_path / "installed"
    installed = subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(target),
            "--python",
            sys.executable,
            str(wheels[0]),
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert installed.returncode == 0, installed.stderr
    loaded = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(target)!r}); "
            "from inventory_lab.config import load_scenario_components; "
            "c = load_scenario_components('constrained_economic_sku_classes'); "
            "assert c.scenario.digest == 'f8ff8bb80f8623c290edb328648b1b113cd476ecc978fe523e0f3d0f446ec940'; "
            "assert c.graph.num_actions == 24000; "
            "assert c.graph.capacity_pools.cycle_length == 7",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert loaded.returncode == 0, loaded.stderr
