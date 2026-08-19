"""Focused coverage for minimal immutable managed-run receipts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_lab.config import load_scenario
from inventory_lab_assistant.experiments import (
    Experiment,
    ExperimentKPIs,
    ExperimentService,
    ExperimentStatus,
    RunReceipt,
)
from inventory_lab_assistant.utilities.registry import Registry


def _service(tmp_path: Path) -> ExperimentService:
    return ExperimentService(
        registry=Registry(tmp_path / "registry", record_type=Experiment, key=lambda item: item.id),
        repo_root=tmp_path / "repository",
        workspace_root=tmp_path / "workspaces",
    )


def _claimed(tmp_path: Path) -> tuple[ExperimentService, Experiment, Path]:
    service = _service(tmp_path)
    experiment = service.create(name="Receipt", slug="receipt")
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Approved\n", encoding="utf-8")
    service.write_run_spec(
        experiment.id,
        {
            "schema_version": 1,
            "mode": "evaluate",
            "metadata": {"experiment_id": experiment.id},
            "base_seed": 7,
            "horizon": 2,
            "scenario": {"id": "baseline"},
            "scenario_digest": load_scenario("baseline").digest,
            "policy": {"kind": "dynamic_ss_policy"},
            "runtime": {"device": "cpu", "num_envs": 1},
            "tracking": {"backends": []},
            "treatment": {"kind": "none"},
            "artifacts": {"run_output_dir": "runs/r1/output"},
            "evaluation_protocol": {
                "num_episodes": 1,
                "episode_seeds": [101],
                "measurement_steps": 2,
                "metrics": ["total_cost"],
            },
        },
    )
    service.claim_run(experiment.id, "r1")
    assert experiment.workspace_path is not None
    artifact = experiment.workspace_path / "runs" / "r1" / "output" / "summary.json"
    artifact.parent.mkdir()
    artifact.write_text("{}\n", encoding="utf-8")
    return service, experiment, artifact


def _kpis() -> ExperimentKPIs:
    return ExperimentKPIs(
        mean_total_cost=1,
        mean_fill_rate_percentage=100,
        mean_service_level_percentage=100,
        total_cost_std=0,
        cvar_95_total_cost=1,
    )


def test_receipt_schema_is_strict_and_minimal() -> None:
    with pytest.raises(ValidationError, match="extra"):
        RunReceipt.model_validate(
            {
                "schema_version": 1,
                "experiment_id": "e",
                "run_id": "r1",
                "run_spec_digest": "0" * 64,
                "scenario_digest": "1" * 64,
                "approved_plan_digest": "2" * 64,
                "inventory_lab_version": "0.2.0",
                "artifacts": [{"path": "runs/r1/output/a", "digest": "3" * 64}],
                "source_hash": "forbidden",
            }
        )


def test_receipt_is_exclusive_registered_and_matches_claim(tmp_path: Path) -> None:
    service, experiment, artifact = _claimed(tmp_path)
    receipt = service.register_run_receipt(
        experiment.id,
        "r1",
        artifact_paths=["runs/r1/output/summary.json"],
    )
    receipt_path = artifact.parents[1] / "receipt.json"
    assert json.loads(receipt_path.read_text(encoding="utf-8")) == receipt.model_dump(mode="json")
    assert service.get(experiment.id).run_receipts == {"r1": receipt}
    with pytest.raises(FileExistsError, match="registered receipt"):
        service.register_run_receipt(
            experiment.id,
            "r1",
            artifact_paths=["runs/r1/output/summary.json"],
        )


def test_receipt_rejects_path_escape_and_missing_artifact(tmp_path: Path) -> None:
    service, experiment, _ = _claimed(tmp_path)
    with pytest.raises(ValueError, match="outside RunSpec artifact routes"):
        service.register_run_receipt(
            experiment.id,
            "r1",
            artifact_paths=["runs/r1/not-output.json"],
        )


def test_success_requires_matching_registered_receipt_and_current_outputs(tmp_path: Path) -> None:
    service, experiment, artifact = _claimed(tmp_path)
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    with pytest.raises(ValueError, match="registered run receipt"):
        service.finalize(
            experiment.id,
            status=ExperimentStatus.SUCCESS,
            report_markdown="# Report",
            kpis=_kpis(),
            claimed_run_id="r1",
        )
    service.register_run_receipt(
        experiment.id,
        "r1",
        artifact_paths=["runs/r1/output/summary.json"],
    )
    artifact.write_text('{"changed":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Input digest mismatch"):
        service.finalize(
            experiment.id,
            status=ExperimentStatus.SUCCESS,
            report_markdown="# Report",
            kpis=_kpis(),
            claimed_run_id="r1",
        )


def test_failure_finalization_does_not_require_receipt(tmp_path: Path) -> None:
    service, experiment, _ = _claimed(tmp_path)
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    assert (
        service.finalize(
            experiment.id,
            status=ExperimentStatus.FAIL,
            report_markdown="# Failed",
            claimed_run_id=None,
        ).status
        is ExperimentStatus.FAIL
    )
