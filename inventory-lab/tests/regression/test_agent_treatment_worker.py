"""End-to-end CPU POC coverage for the version-2 treatment worker."""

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
DRIVER_PATH = (
    INVENTORY_LAB_ROOT / "examples/ss/dynamic_policy_inputs_driver.py"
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
def poc_experiment(tmp_path: Path) -> Path:
    """Create a bounded one-step CPU experiment for real worker subprocesses."""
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
            "description": "One-step CPU dynamic-input treatment-worker POC.",
            "name": "agent_treatment_worker_poc",
            "owner": "tests",
            "seed": 31415,
            "tags": ["poc", "treatment_worker", "dynamic_policy_inputs"],
        }
    )
    experiment["simulator"] = str(simulator_path)
    experiment["evaluation"] = str(evaluation_path)
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        yaml.safe_dump(experiment, sort_keys=False),
        encoding="utf-8",
    )
    return experiment_path


def _worker_command(
    experiment_path: Path,
    treatment_id: str,
    parameters: Mapping[str, Any],
) -> list[str]:
    return [
        sys.executable,
        str(WORKER_PATH),
        "--experiment",
        str(experiment_path),
        "--base-dir",
        str(INVENTORY_LAB_ROOT),
        "--driver",
        f"{DRIVER_PATH.resolve()}:build_treatment",
        "--treatment-id",
        treatment_id,
        "--parameters-json",
        json.dumps(parameters, separators=(",", ":"), sort_keys=True),
    ]


def _run_worker(
    *,
    experiment_path: Path,
    treatment_id: str,
    parameters: Mapping[str, Any],
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [
            *_worker_command(experiment_path, treatment_id, parameters),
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
        "worker_contract_version": 2,
    }

    run_dir = Path(payload["run_dir"])
    assert run_dir.is_dir()
    assert run_dir.is_relative_to(output_root.resolve())
    assert {path.name for path in run_dir.iterdir()} == REQUIRED_ARTIFACTS
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    episodes = pd.read_parquet(run_dir / "episodes.parquet")
    assert len(episodes) == 1
    return payload, manifest, episodes


def _validate_worker(
    experiment_path: Path,
    treatment_id: str,
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    completed = subprocess.run(
        [*_worker_command(experiment_path, treatment_id, parameters), "--validate-only"],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_dynamic_input_treatments_change_orders_and_costs_with_named_pairing(
    poc_experiment: Path,
    tmp_path: Path,
) -> None:
    treatments: dict[str, Mapping[str, Any]] = {
        "baseline": {},
        "candidate": {"fixed_order_scale_by_step": [9.0]},
    }
    runs: dict[str, tuple[dict[str, Any], dict[str, Any], pd.DataFrame]] = {}
    validations: dict[str, dict[str, Any]] = {}
    for treatment_id, parameters in treatments.items():
        validations[treatment_id] = _validate_worker(
            poc_experiment,
            treatment_id,
            parameters,
        )
        runs[treatment_id] = _run_worker(
            experiment_path=poc_experiment,
            treatment_id=treatment_id,
            parameters=parameters,
            output_root=tmp_path / "runs" / treatment_id,
        )

        manifest = runs[treatment_id][1]
        treatment = manifest["extra"]["treatment"]
        assert manifest["extra"]["worker_contract_version"] == 2
        assert manifest["config_snapshot"]["policy"] == {
            "kind": "dynamic_ss_policy"
        }
        assert treatment["driver"] == f"{DRIVER_PATH.resolve()}:build_treatment"
        assert treatment["parameters"] == parameters
        assert treatment["runtime"] == {
            "action_metric_mask_active": False,
            "policy_input_provider_active": True,
        }
        assert validations[treatment_id]["worker_contract_version"] == 2
        assert validations[treatment_id]["treatment"] == treatment

    baseline_manifest = runs["baseline"][1]
    candidate_manifest = runs["candidate"][1]
    candidate_schedules = candidate_manifest["extra"]["treatment"]["metadata"][
        "resolved_scale_schedules"
    ]
    assert candidate_schedules["fixed_order_scale_by_step"] == [9.0]
    assert all(
        values == [1.0]
        for name, values in candidate_schedules.items()
        if name != "fixed_order_scale_by_step"
    )
    fixed_fields = (
        "config_snapshot",
        "device",
        "experiment_name",
        "git_dirty",
        "git_sha",
        "run_type",
        "seeds",
    )
    assert {key: baseline_manifest[key] for key in fixed_fields} == {
        key: candidate_manifest[key] for key in fixed_fields
    }

    baseline_episodes = runs["baseline"][2]
    candidate_episodes = runs["candidate"][2]
    assert baseline_episodes["total_requested_quantity"].tolist() != (
        candidate_episodes["total_requested_quantity"].tolist()
    )
    assert baseline_episodes["total_cost"].tolist() != (
        candidate_episodes["total_cost"].tolist()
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
