"""Wheel-level dependency direction and installed API tests."""

from __future__ import annotations

import os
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
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _run(
        ["uv", "build", "--wheel", "--package", "inventory-lab", "--out-dir", str(wheels)],
        cwd=repository,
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
        cwd=repository,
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
from inventory_lab.config import load_scenario
from inventory_lab_assistant.experiments import validate_run_spec
assert version('inventory-lab') == '0.2.0'
assert version('inventory-lab-assistant') == '0.2.0'
assert inventory_lab.__version__ == '0.2.0'
scenario = load_scenario('baseline')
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
for module in (inventory_lab, inventory_lab_assistant):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(Path(__import__('sys').prefix).resolve())
    assert 'retail-inventory-lab' not in str(path)
"""
    venv = tmp_path / "base"
    _run([sys.executable, "-m", "venv", str(venv)], cwd=tmp_path)
    python = venv / "bin" / "python"
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--offline",
            "--find-links",
            str(wheels),
            str(inventory_wheel),
            str(assistant_wheel),
        ],
        cwd=tmp_path,
        env=environment,
    )
    _run([str(python), "-c", script], cwd=tmp_path, env=environment)
