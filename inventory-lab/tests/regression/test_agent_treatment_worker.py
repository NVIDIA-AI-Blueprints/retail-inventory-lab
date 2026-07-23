"""End-to-end POC coverage for the repository-local treatment worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
INVENTORY_LAB_ROOT = REPOSITORY_ROOT / "inventory-lab"
WORKER_PATH = (
    REPOSITORY_ROOT
    / "agent/src/skills/experiment-workflow/scripts/run_treatment.py"
)
BASE_EXPERIMENT_PATH = (
    INVENTORY_LAB_ROOT
    / "configs/experiments/ts1_lead_time_evaluation_base.yaml"
)
REQUIRED_ARTIFACTS = {
    "episodes.parquet",
    "manifest.json",
    "node_sku_kpis.parquet",
    "summary.json",
}


@pytest.fixture
def poc_assets(tmp_path: Path) -> tuple[Path, Path]:
    """Create one-step config and trusted local drivers for subprocess runs."""
    simulator = yaml.safe_load(
        (
            INVENTORY_LAB_ROOT
            / "configs/simulator/ts1_lead_time_evaluation.yaml"
        ).read_text(encoding="utf-8")
    )
    simulator.update(
        {
            "episode_horizon": 1,
            "name": "agent_treatment_worker_poc",
            "num_envs": 1,
            "profile_step_timing": False,
        }
    )
    simulator_path = tmp_path / "simulator.yaml"
    simulator_path.write_text(
        yaml.safe_dump(simulator, sort_keys=False),
        encoding="utf-8",
    )

    evaluation = yaml.safe_load(
        (
            INVENTORY_LAB_ROOT
            / "configs/evaluation/monte_carlo_lead_time.yaml"
        ).read_text(encoding="utf-8")
    )
    evaluation.update(
        {
            "measurement_steps": 1,
            "name": "agent_treatment_worker_poc",
            "num_episodes": 1,
            "seeds": [31415],
            "warmup_steps": 0,
        }
    )
    evaluation_path = tmp_path / "evaluation.yaml"
    evaluation_path.write_text(
        yaml.safe_dump(evaluation, sort_keys=False),
        encoding="utf-8",
    )

    experiment = yaml.safe_load(BASE_EXPERIMENT_PATH.read_text(encoding="utf-8"))
    experiment["metadata"].update(
        {
            "description": "One-step CPU treatment-worker POC fixture.",
            "name": "agent_treatment_worker_poc",
            "owner": "tests",
            "seed": 31415,
            "tags": ["poc", "treatment_worker"],
        }
    )
    experiment["simulator"] = str(simulator_path)
    experiment["evaluation"] = str(evaluation_path)
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        yaml.safe_dump(experiment, sort_keys=False),
        encoding="utf-8",
    )

    driver_path = tmp_path / "driver.py"
    driver_path.write_text(
        """\
from __future__ import annotations

from numbers import Real

import torch

from inventory_lab.policies import ForecastSSPolicy


def _numeric_parameter(parameters, name):
    if set(parameters) != {name}:
        raise ValueError(f"expected exactly the {name!r} parameter")
    value = parameters[name]
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name!r} must be numeric")
    return float(value)


class ScaledMeanForecaster:
    def __init__(self, forecast):
        self._forecast = forecast

    def forecast(self, state):
        return self._forecast.unsqueeze(0).expand(state.inventory.shape[0], -1)


class ConstantOrderPolicy:
    def __init__(self, *, num_actions, quantity):
        self._num_actions = num_actions
        self._quantity = quantity

    def __call__(self, state):
        return torch.full(
            (state.inventory.shape[0], self._num_actions),
            self._quantity,
            dtype=torch.float32,
            device=state.inventory.device,
        )


def build_forecaster_treatment(components, parameters):
    scale = _numeric_parameter(parameters, "provider_scale")
    resolved = torch.round(components.lead_time_module.mu_e * scale).clamp(
        min=components.lead_time_module.clamp_min,
        max=components.lead_time_module.clamp_max,
    )
    policy = ForecastSSPolicy(
        components.graph,
        components.demand_sampler,
        components.cost_module,
    )
    return {
        "policy": policy,
        "lead_time_forecaster": ScaledMeanForecaster(resolved),
        "action_metric_mask": policy.active_action_mask,
        "metadata": {
            "provider_scale": scale,
            "resolved_forecast": resolved.tolist(),
        },
    }


def build_policy_treatment(components, parameters):
    quantity = _numeric_parameter(parameters, "order_quantity")
    return {
        "policy": ConstantOrderPolicy(
            num_actions=components.graph.num_actions,
            quantity=quantity,
        ),
        "lead_time_forecaster": None,
        "action_metric_mask": None,
        "metadata": {"resolved_order_quantity": quantity},
    }
""",
        encoding="utf-8",
    )
    return experiment_path, driver_path


def _run_worker(
    *,
    experiment_path: Path,
    driver_reference: str,
    treatment_id: str,
    parameters: Mapping[str, float],
    output_root: Path,
) -> tuple[dict[str, Any], Path, dict[str, Any], pd.DataFrame]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            str(WORKER_PATH),
            "--experiment",
            str(experiment_path),
            "--base-dir",
            str(INVENTORY_LAB_ROOT),
            "--driver",
            driver_reference,
            "--treatment-id",
            treatment_id,
            "--parameters-json",
            json.dumps(parameters, separators=(",", ":"), sort_keys=True),
            "--output-dir",
            str(output_root),
        ],
        cwd=REPOSITORY_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.count("\n") == 1
    payload = json.loads(completed.stdout)
    assert payload == {
        "run_dir": payload["run_dir"],
        "status": "completed",
        "treatment_id": treatment_id,
        "worker_contract_version": 1,
    }

    run_dir = Path(payload["run_dir"])
    assert run_dir.is_dir()
    assert run_dir.is_relative_to(output_root.resolve())
    assert {path.name for path in run_dir.iterdir()} == REQUIRED_ARTIFACTS
    assert list(output_root.rglob("manifest.json")) == [run_dir / "manifest.json"]
    assert not list(output_root.rglob("trajectories"))
    assert not list(output_root.rglob("*analysis*"))

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    episodes = pd.read_parquet(run_dir / "episodes.parquet")
    assert len(episodes) == 1
    assert (run_dir / "node_sku_kpis.parquet").is_file()
    assert (run_dir / "summary.json").is_file()
    return payload, run_dir, manifest, episodes


def _assert_manifest_contract(
    *,
    manifest: Mapping[str, Any],
    treatment_id: str,
    driver_reference: str,
    parameters: Mapping[str, float],
    forecaster_active: bool,
) -> None:
    assert manifest["run_type"] == "evaluate"
    assert manifest["device"] == "cpu"
    assert manifest["git_sha"] != "unknown"
    assert manifest["seeds"] == [31415]
    assert manifest["extra"]["worker_contract_version"] == 1
    treatment = manifest["extra"]["treatment"]
    assert treatment["id"] == treatment_id
    assert treatment["driver"] == driver_reference
    assert Path(treatment["driver"].split(":", maxsplit=1)[0]).is_absolute()
    assert treatment["parameters"] == parameters
    assert treatment["runtime"] == {
        "action_metric_mask_active": forecaster_active,
        "lead_time_forecaster_active": forecaster_active,
    }


def _assert_fixed_manifest_context(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> None:
    fixed_fields = (
        "config_snapshot",
        "device",
        "experiment_name",
        "git_dirty",
        "git_sha",
        "run_type",
        "seeds",
    )
    assert {key: baseline[key] for key in fixed_fields} == {
        key: candidate[key] for key in fixed_fields
    }
    assert (
        baseline["extra"]["worker_contract_version"]
        == candidate["extra"]["worker_contract_version"]
        == 1
    )


def test_forecaster_treatments_execute_and_preserve_named_stream_pairing(
    poc_assets: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    experiment_path, driver_path = poc_assets
    driver_reference = f"{driver_path.resolve()}:build_forecaster_treatment"
    runs: dict[str, tuple[dict[str, Any], Path, dict[str, Any], pd.DataFrame]] = {}
    for treatment_id, provider_scale in (("baseline", 1.0), ("candidate", 1.1)):
        runs[treatment_id] = _run_worker(
            experiment_path=experiment_path,
            driver_reference=driver_reference,
            treatment_id=treatment_id,
            parameters={"provider_scale": provider_scale},
            output_root=tmp_path / "forecaster" / treatment_id,
        )
        _assert_manifest_contract(
            manifest=runs[treatment_id][2],
            treatment_id=treatment_id,
            driver_reference=driver_reference,
            parameters={"provider_scale": provider_scale},
            forecaster_active=True,
        )

    baseline_manifest = runs["baseline"][2]
    candidate_manifest = runs["candidate"][2]
    baseline_episodes = runs["baseline"][3]
    candidate_episodes = runs["candidate"][3]
    _assert_fixed_manifest_context(baseline_manifest, candidate_manifest)
    assert (
        baseline_manifest["extra"]["treatment"]["metadata"]["resolved_forecast"]
        != candidate_manifest["extra"]["treatment"]["metadata"]["resolved_forecast"]
    )
    assert baseline_episodes["total_requested_quantity"].tolist() != (
        candidate_episodes["total_requested_quantity"].tolist()
    )

    pairing_fields = (
        "episode_id",
        "master_seed",
        "rollout_seed",
        "demand_seed",
        "actual_lead_time_seed",
        "randomness_contract_version",
        "randomness_scope",
        "rollout_group_seed",
        "rank",
        "world_size",
        "batch_row",
        "batch_cycle",
        "rollout_batch_size",
    )
    assert baseline_episodes[list(pairing_fields)].to_dict("records") == (
        candidate_episodes[list(pairing_fields)].to_dict("records")
    )


def test_policy_only_treatments_execute_with_seed_pairing_fallback(
    poc_assets: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    experiment_path, driver_path = poc_assets
    driver_reference = f"{driver_path.resolve()}:build_policy_treatment"
    runs: dict[str, tuple[dict[str, Any], Path, dict[str, Any], pd.DataFrame]] = {}
    for treatment_id, order_quantity in (("baseline", 0.0), ("candidate", 1.0)):
        runs[treatment_id] = _run_worker(
            experiment_path=experiment_path,
            driver_reference=driver_reference,
            treatment_id=treatment_id,
            parameters={"order_quantity": order_quantity},
            output_root=tmp_path / "policy" / treatment_id,
        )
        _assert_manifest_contract(
            manifest=runs[treatment_id][2],
            treatment_id=treatment_id,
            driver_reference=driver_reference,
            parameters={"order_quantity": order_quantity},
            forecaster_active=False,
        )

    baseline_manifest = runs["baseline"][2]
    candidate_manifest = runs["candidate"][2]
    baseline_episodes = runs["baseline"][3]
    candidate_episodes = runs["candidate"][3]
    _assert_fixed_manifest_context(baseline_manifest, candidate_manifest)
    assert baseline_episodes["total_requested_quantity"].tolist() != (
        candidate_episodes["total_requested_quantity"].tolist()
    )
    assert baseline_episodes[
        ["episode_id", "master_seed", "rollout_seed"]
    ].to_dict("records") == candidate_episodes[
        ["episode_id", "master_seed", "rollout_seed"]
    ].to_dict("records")

    named_stream_fields = {
        "actual_lead_time_seed",
        "demand_seed",
        "randomness_contract_version",
        "randomness_scope",
        "rollout_group_seed",
    }
    assert named_stream_fields.isdisjoint(baseline_episodes.columns)
    assert named_stream_fields.isdisjoint(candidate_episodes.columns)
