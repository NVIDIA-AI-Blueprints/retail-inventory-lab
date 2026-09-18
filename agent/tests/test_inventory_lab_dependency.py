"""Wheel-level dependency direction and installed API tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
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
    """Fresh base, MLflow-extra, and assistant installs prove dependency boundaries."""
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
    assert "Requires-Dist: inventory-lab[mlflow]==0.2.0" in metadata
    assert 'Requires-Dist: inventory-lab[torchrl]==0.2.0; extra == "torchrl"' in metadata

    with zipfile.ZipFile(inventory_wheel) as archive:
        metadata_name = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        inventory_metadata = archive.read(metadata_name).decode("utf-8")
    requirements = [
        line.removeprefix("Requires-Dist: ") for line in inventory_metadata.splitlines()
        if line.startswith("Requires-Dist: ")
    ]
    assert "Provides-Extra: mlflow" in inventory_metadata
    assert 'mlflow>=2.21; extra == "mlflow"' in requirements
    assert not any(requirement.startswith("mlflow") and ";" not in requirement for requirement in requirements)
    assert not any("omegaconf" in requirement.lower() for requirement in requirements)
    assert not any("inventory-lab-assistant" in requirement for requirement in requirements)
    configuration = tomllib.loads((build_repository / "inventory-lab" / "pyproject.toml").read_text())
    assert not any("setuptools-scm" in requirement for requirement in configuration["build-system"]["requires"])

    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    for key in tuple(environment):
        if key.startswith("MLFLOW_"):
            environment.pop(key)
    core_script = """
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import sys
import inventory_lab
from inventory_lab.config import RuntimeConfig, load_scenario_components
from inventory_lab.envs import make_scenario_vec_env
from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
assert version('inventory-lab') == '0.2.0'
assert Path(inventory_lab.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert load_scenario_components('baseline', device='cpu').graph.compiled_graph_id == '06aa1e76c9bec6aa'
env = make_scenario_vec_env(scenario='baseline', runtime=RuntimeConfig(device='cpu', num_envs=1),
                            horizon=2, base_seed=42,
                            observation=ObservationConstructionConfig(time_scale_steps=2),
                            action_decoder=ActionConfig(method="clamp", scale=1.0, round_to_int=False))
env.reset()
import torch
env.step(torch.zeros(env.action_space.shape))
env.close()
"""
    missing_script = """
import io
import logging
from inventory_lab.config.tracking import TrackingConfig, TensorBoardConfig, MLflowConfig
from inventory_lab.tracking.tracker import create_tracker
for name in ('mlflow', 'omegaconf', 'setuptools_scm', 'inventory_lab_assistant'):
    assert find_spec(name) is None, name
messages = io.StringIO()
handler = logging.StreamHandler(messages)
logger = logging.getLogger('inventory_lab.tracking.tracker')
logger.addHandler(handler)
tracker = create_tracker(TrackingConfig(tensorboard=TensorBoardConfig(enabled=False),
                                       mlflow=MLflowConfig(enabled=True)))
assert tracker.trackers == []
assert 'Skipping MLflow backend' in messages.getvalue()
assert 'inventory-lab[mlflow]' in messages.getvalue()
assert 'uv sync --directory inventory-lab --extra mlflow' in messages.getvalue()
"""
    mlflow_script = """
import mlflow
from inventory_lab.config.tracking import TrackingConfig, TensorBoardConfig, MLflowConfig
from inventory_lab.tracking.tracker import create_tracker
tracker = create_tracker(TrackingConfig(tensorboard=TensorBoardConfig(enabled=False),
    mlflow=MLflowConfig(enabled=True, tracking_uri='sqlite:///wheel-test.db', experiment_name='wheel-test')))
assert len(tracker.trackers) == 1
tracker.start_run(run_name='installed-wheel')
run_id = mlflow.active_run().info.run_id
tracker.log_metrics({'cost': 1.0})
tracker.end_run()
assert mlflow.get_run(run_id).data.metrics['cost'] == 1.0
"""
    for name, requirement, script in (
        ("base", str(inventory_wheel), core_script + missing_script),
        ("mlflow", "inventory-lab[mlflow]==0.2.0", core_script + mlflow_script),
    ):
        install_dir = tmp_path / name
        _run([sys.executable, "-m", "venv", str(install_dir)], cwd=tmp_path)
        python = install_dir / "bin" / "python"
        _run(
            ["uv", "pip", "install", "--python", str(python), "--find-links", str(wheels), requirement],
            cwd=install_dir, env=environment,
        )
        _run([str(python), "-c", script], cwd=install_dir, env=environment)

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
retail = load_scenario('retail_18n_100sku_v1')
assert load_scenario_components('baseline', device='cpu').graph.compiled_graph_id == '06aa1e76c9bec6aa'
assert load_scenario_components('retail_18n_100sku_v1', device='cpu').graph.compiled_graph_id == 'retail_18n_100sku_v1'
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
assert retail.digest
for module in (inventory_lab, inventory_lab_assistant):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(Path(__import__('sys').prefix).resolve())
    assert 'retail-inventory-lab' not in str(path)
"""
    venv = tmp_path / "assistant"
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
            str(assistant_wheel),
        ],
        cwd=tmp_path,
        env=environment,
    )
    _run([str(python), "-c", script + mlflow_script], cwd=venv, env=environment)
