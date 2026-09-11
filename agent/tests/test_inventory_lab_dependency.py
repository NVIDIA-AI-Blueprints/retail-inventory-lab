"""Wheel-level dependency direction and installed API tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def _run(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def test_built_wheels_expose_versioned_one_way_dependency_and_installed_apis(tmp_path: Path) -> None:
    """One isolated base-wheel install proves dependency direction and RunSpec imports."""
    repository = Path(__file__).resolve().parents[2]
    build_repository = tmp_path / "source"
    build_repository.mkdir()
    shutil.copy2(repository / "pyproject.toml", build_repository / "pyproject.toml")
    for project in ("inventory-lab", "agent"):
        source_project = repository / project
        build_project = build_repository / project
        build_project.mkdir()
        shutil.copy2(source_project / "pyproject.toml", build_project / "pyproject.toml")
        shutil.copy2(source_project / "README.md", build_project / "README.md")
        shutil.copytree(source_project / "src", build_project / "src")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _run(
        ["uv", "build", "--wheel", "--package", "inventory-lab", "--out-dir", str(wheels)],
        cwd=build_repository,
    )
    _run(
        [
            "uv",
            "build",
            "--wheel",
            "--package",
            "inventory-lab-assistant",
            "--out-dir",
            str(wheels),
        ],
        cwd=build_repository,
    )
    inventory_wheel = next(wheels.glob("inventory_lab-0.2.0-*.whl"))
    assistant_wheel = next(wheels.glob("inventory_lab_assistant-0.2.0-*.whl"))

    with zipfile.ZipFile(assistant_wheel) as archive:
        metadata_name = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        metadata = archive.read(metadata_name).decode("utf-8")
    assert "Requires-Dist: inventory-lab==0.2.0" in metadata
    assert 'Requires-Dist: inventory-lab[torchrl]==0.2.0; extra == "torchrl"' in metadata

    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    script = """
from importlib.metadata import version
from pathlib import Path
import inventory_lab
import inventory_lab_assistant
from importlib.util import find_spec
from inventory_lab.config import load_scenario, load_scenario_components
from inventory_lab_assistant.experiments import validate_run_spec
assert version('inventory-lab') == '0.2.0'
assert version('inventory-lab-assistant') == '0.2.0'
assert inventory_lab.__version__ == '0.2.0'
scenario = load_scenario('baseline')
ts1 = load_scenario('ts1')
assert load_scenario_components('baseline', device='cpu').graph.compiled_graph_id == '06aa1e76c9bec6aa'
assert load_scenario_components('ts1', device='cpu').graph.compiled_graph_id == 'ts1_compiled_00000001'
assert find_spec('inventory_lab.config.network') is None
for name in ('NetworkConfig', 'NodeConfig', 'EdgeConfig'):
    assert not hasattr(__import__('inventory_lab.config', fromlist=[name]), name)
spec = validate_run_spec({
 'schema_version': 1, 'mode': 'evaluate',
 'metadata': {'experiment_id': 'wheel-test'},
 'base_seed': 1, 'horizon': 2, 'scenario': {'id': 'baseline'},
 'scenario_digest': scenario.digest, 'policy': {'kind': 'dynamic_ss_policy'},
 'runtime': {'device': 'cpu', 'num_envs': 1}, 'tracking': {'backends': []},
 'treatment': {'kind': 'none'},
 'artifacts': {'run_output_dir': 'runs/r1'},
 'evaluation_protocol': {'num_episodes': 1, 'episode_seeds': [1], 'measurement_steps': 2, 'metrics': ['total_cost']},
})
assert spec.mode == 'evaluate'
assert ts1.digest
for module in (inventory_lab, inventory_lab_assistant):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(Path(__import__('sys').prefix).resolve())
    assert 'retail-inventory-lab' not in str(path)
"""
    venv = tmp_path / "base"
    _run([sys.executable, "-m", "venv", str(venv)], cwd=tmp_path)
    python = venv / "bin" / "python"
    # Allow dependency resolution, as the wheel builds do, without requiring a warm cache.
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--find-links",
            str(wheels),
            str(inventory_wheel),
            str(assistant_wheel),
        ],
        cwd=tmp_path,
        env=environment,
    )
    _run([str(python), "-c", script], cwd=tmp_path, env=environment)
