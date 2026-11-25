# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check isolated wheel/minimal and supported TorchRL endpoint contracts with uv."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


def torchrl_endpoints() -> list[str]:
    """The declared TorchRL floor and the newest release in its minor series.

    Read from the package's own ``torchrl`` extra, so a dependency bump moves the checked
    endpoints with it instead of leaving them on the previous range.
    """
    extra = tomllib.loads((PACKAGE / "pyproject.toml").read_text())["project"]["optional-dependencies"]["torchrl"]
    spec = next(item for item in extra if re.match(r"torchrl\s*[<>=!~]", item))
    floor = re.search(r">=\s*([0-9]+)\.([0-9]+)\.([0-9]+)", spec)
    if floor is None:
        raise RuntimeError(f"torchrl requirement has no x.y.z floor: {spec!r}")
    major, minor, patch = floor.groups()
    return [f"{major}.{minor}.{patch}", f"{major}.{minor}.*"]

MINIMAL_PROBE = '''
import importlib.util
import inventory_lab
import torch
from inventory_lab.config import ActionConfig, ObservationConstructionConfig, RuntimeConfig
from inventory_lab.envs import make_scenario_vec_env, make_scenario_torchrl_env
assert importlib.util.find_spec("torchrl") is None, "minimal environment contains TorchRL"
kwargs = dict(scenario="constrained_economic_sku_classes", runtime=RuntimeConfig(device="cpu", num_envs=2),
              horizon=4, base_seed=17, observation=ObservationConstructionConfig(time_scale_steps=4),
              action_decoder=ActionConfig())
env = make_scenario_vec_env(**kwargs)
try:
    obs, _ = env.reset()
    assert obs.shape == (2, env.observation_dim)
    obs, reward, terminated, truncated, info = env.step(torch.zeros(2, env.num_actions))
    assert obs.shape == (2, env.observation_dim)
    assert reward.shape == (2,) and torch.isfinite(reward).all()
finally:
    env.close()
try:
    make_scenario_torchrl_env(**kwargs)
except ImportError as exc:
    assert "TorchRL support requires the optional dependency extra" in str(exc), str(exc)
else:
    raise AssertionError("missing-extra boundary accepted TorchRL construction")
print("MINIMAL_WHEEL_CONTRACT_PASSED", inventory_lab.__file__)
'''
VERSION_PROBE = '''
import importlib.metadata as m, json, sys, inventory_lab
from pathlib import Path
assert Path(inventory_lab.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), inventory_lab.__file__
print(json.dumps(dict(python=sys.version, source=inventory_lab.__file__,
    versions={name: m.version(name) for name in ("torch", "inventory-lab", "torchrl", "tensordict")
              if m.packages_distributions().get(name.replace("-", "_"))}), indent=2))
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("minimal", "torchrl-bounds"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Each invocation is fresh; retain earlier evidence without recycling environments.
    import tempfile
    run = Path(tempfile.mkdtemp(prefix=f"{args.mode}-", dir=output))
    env = {key: value for key, value in os.environ.items()
           if key not in {"PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}}
    env["CUDA_VISIBLE_DEVICES"] = ""
    commands: list[dict[str, object]] = []

    def execute(label: str, command: list[str], *, timeout: int = 900) -> None:
        log = run / f"{len(commands):02d}-{label}.log"
        record: dict[str, object] = {"command": command, "cwd": str(run), "log": str(log)}
        commands.append(record)
        print(f"{label}: {command!r}; log={log}", flush=True)
        try:
            with log.open("w") as stream:
                result = subprocess.run(command, cwd=run, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=timeout, check=False)
            record["exit_code"] = result.returncode
            if result.returncode:
                raise RuntimeError(f"{label} failed ({result.returncode}); see {log}")
        except subprocess.TimeoutExpired:
            record["timeout_seconds"] = timeout
            raise
        finally:
            (run / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")

    source = run / "source"
    shutil.copytree(PACKAGE, source, ignore=shutil.ignore_patterns(
        ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "*.egg-info", "build", "dist",
    ))
    execute("build-wheel", ["uv", "build", "--no-config", "--wheel", "--out-dir", str(run / "dist"), str(source)])
    wheels = list((run / "dist").glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected exactly one checkout wheel, found {wheels}")
    endpoints = [None] if args.mode == "minimal" else torchrl_endpoints()
    for endpoint in endpoints:
        label = endpoint or "minimal"
        python = run / label / "bin" / "python"
        execute(f"{label}-venv", ["uv", "venv", "--no-config", "--python", "3.11", str(python.parent.parent)])
        requirements = [str(wheels[0])]
        if endpoint:
            requirements += [f"torchrl=={endpoint}", "pytest>=8"]
        execute(f"{label}-install", ["uv", "pip", "install", "--no-config", "--python", str(python),
                                    "--torch-backend", "cpu", *requirements])
        prefix = ["uv", "run", "--no-project", "--no-config", "--python", str(python)]
        execute(f"{label}-versions", [*prefix, "python", "-c", VERSION_PROBE])
        if endpoint is None:
            execute("minimal-probe", [*prefix, "python", "-c", MINIMAL_PROBE], timeout=120)
        else:
            # Copy only the complete adapter module: never import the source tree or
            # root conftest in a wheel contract check, and fail on missing/empty tests.
            adapter = run / f"adapter-{endpoint}" / "test_torchrl_env.py"
            adapter.parent.mkdir()
            shutil.copy2(PACKAGE / "tests/unit/test_torchrl_env.py", adapter)
            report = run / f"{endpoint}-pytest.xml"
            execute(f"{label}-adapter", [*prefix, "python", "-m", "pytest", "-p", "no:cacheprovider",
                                        str(adapter), f"--junitxml={report}", "-v"], timeout=300)
            cases = list(ET.parse(report).iter("testcase"))
            if not cases or any(case.find("skipped") is not None for case in cases):
                raise RuntimeError(f"{endpoint}: missing tests or unexpected skips in {report}")
            boundary = [case for case in cases if case.attrib["name"].startswith("test_specs_and_rollout_")]
            if len(boundary) != 2:
                raise RuntimeError(f"{endpoint}: expected both scenario/KPI boundary cases in {report}")
    print(f"{args.mode} PASSED; evidence: {run}", flush=True)


if __name__ == "__main__":
    main()
