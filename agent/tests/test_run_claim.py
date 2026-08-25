"""Focused tests for trusted local run drafts and immutable claims."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import pytest

from inventory_lab.config import ScenarioReference, load_scenario
from inventory_lab_assistant.experiments import (
    Experiment,
    ExperimentKPIs,
    ExperimentService,
    ExperimentStatus,
)
from inventory_lab_assistant.utilities.registry import Registry


def _service(tmp_path: Path) -> ExperimentService:
    return ExperimentService(
        registry=Registry(tmp_path / "registry", record_type=Experiment, key=lambda item: item.id),
        repo_root=tmp_path / "repository",
        workspace_root=tmp_path / "agent-state" / "experiment-workspaces",
    )


def _spec(experiment_id: str, *, run_id: str = "r1") -> dict[str, object]:
    return {
        "schema_version": 1,
        "mode": "evaluate",
        "metadata": {"experiment_id": experiment_id},
        "base_seed": 7,
        "horizon": 10,
        "scenario": {"id": "baseline"},
        "scenario_digest": load_scenario("baseline").digest,
        "policy": {"kind": "dynamic_ss_policy"},
        "runtime": {"device": "cpu", "num_envs": 1},
        "tracking": {"backends": []},
        "treatment": {"kind": "none"},
        "artifacts": {
            "run_output_dir": f"runs/{run_id}",
        },
        "evaluation_protocol": {
            "num_episodes": 1,
            "episode_seeds": [101],
            "measurement_steps": 10,
            "metrics": ["total_cost"],
        },
    }


def _train_spec(experiment_id: str, *, run_id: str = "r1") -> dict[str, object]:
    value = _spec(experiment_id, run_id=run_id)
    value.pop("evaluation_protocol")
    value["mode"] = "train"
    value["policy"] = {
        "kind": "fresh_mlp",
        "architecture": {"family": "mlp", "hidden_sizes": [32], "activation": "relu"},
        "observation": {"time_scale_steps": 10},
        "action_decoder": {"method": "softplus", "scale": 10.0, "round_to_int": True},
    }
    value["training_protocol"] = {
        "algorithm": "ppo",
        "optimizer": {"name": "adam", "lr": 0.001},
        "training": {
            "total_steps": 100,
            "rollout_length": 10,
            "minibatch_size": 4,
            "update_epochs": 2,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_loss_coef": 0.5,
            "entropy_coef": 0.01,
        },
    }
    return value


def _complete_kpis() -> ExperimentKPIs:
    return ExperimentKPIs(
        mean_total_cost=100.0,
        mean_fill_rate_percentage=98.0,
        mean_service_level_percentage=97.0,
        total_cost_std=5.0,
        cvar_95_total_cost=110.0,
    )


def test_creation_uses_dedicated_workspace_and_preserves_repository_plan(tmp_path: Path) -> None:
    experiment = _service(tmp_path).create(name="Test", slug="test")
    workspace = tmp_path / "agent-state" / "experiment-workspaces" / "test"
    assert experiment.workspace_path == workspace
    assert experiment.run_spec_path == workspace / "run.yaml"
    assert experiment.run_dir_path == workspace / "runs"
    assert experiment.report_md_path == workspace / "reports" / "final-report.md"
    assert experiment.plan_md_path is not None and experiment.plan_md_path.is_file()


def test_invalid_draft_writes_nothing(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    invalid = _spec(experiment.id)
    invalid["scenario_digest"] = "0" * 64
    with pytest.raises(ValueError, match="scenario_digest"):
        service.write_run_spec(experiment.id, invalid)
    assert experiment.run_spec_path is not None and not experiment.run_spec_path.exists()


def test_valid_draft_is_atomically_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    replacements: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def observe(source: Path, destination: Path) -> None:
        replacements.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", observe)
    identity = service.write_run_spec(experiment.id, _spec(experiment.id))
    assert identity["scenario_digest"] == load_scenario("baseline").digest
    assert replacements and replacements[-1][1] == experiment.run_spec_path
    assert replacements[-1][0].parent == replacements[-1][1].parent


def test_draft_identity_mismatch_blocks_load_and_claim(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.run_spec_path is not None and experiment.workspace_path is not None
    service.write_run_spec(experiment.id, _spec(experiment.id))
    experiment.run_spec_path.write_text(
        experiment.run_spec_path.read_text(encoding="utf-8").replace(experiment.id, "other-experiment"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"metadata\.experiment_id"):
        service.load_run_spec(experiment.id)
    with pytest.raises(ValueError, match=r"metadata\.experiment_id"):
        service.claim_run(experiment.id, "r1")

    assert not (experiment.workspace_path / "runs" / "r1").exists()
    assert service.get(experiment.id).run_claims == {}


def test_claim_is_exclusive_and_independent_of_later_draft(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Approved plan\n", encoding="utf-8")
    service.write_run_spec(experiment.id, _spec(experiment.id))
    claim = service.claim_run(experiment.id, "r1")
    frozen = claim.run_spec_path.read_bytes()
    changed = _spec(experiment.id, run_id="r2")
    changed["base_seed"] = 99
    service.write_run_spec(experiment.id, changed)
    assert claim.run_spec_path.read_bytes() == frozen
    assert service.load_run_spec(experiment.id, run_id="r1").base_seed == 7
    assert claim.approved_plan_digest == hashlib.sha256(b"# Approved plan\n").hexdigest()
    with pytest.raises(FileExistsError):
        service.claim_run(experiment.id, "r1")


@pytest.mark.parametrize(
    ("field", "reserved_path"),
    [
        ("run_output_dir", "runs/r1/run-spec.json"),
        ("checkpoint_dir", "runs/r1/receipt.json/checkpoints"),
        ("policy_bundle_path", "runs/r1/run-spec.json/policy.pt"),
    ],
)
def test_claim_rejects_artifact_routes_overlapping_claim_metadata(
    tmp_path: Path, field: str, reserved_path: str
) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Plan\n", encoding="utf-8")
    value = _train_spec(experiment.id)
    value["artifacts"][field] = reserved_path  # type: ignore[index]
    service.write_run_spec(experiment.id, value)

    with pytest.raises(ValueError, match="overlaps claim-owned metadata"):
        service.claim_run(experiment.id, "r1")


def test_claim_allows_ordinary_nested_artifact_routes(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Plan\n", encoding="utf-8")
    value = _train_spec(experiment.id)
    value["artifacts"] = {
        "run_output_dir": "runs/r1/outputs",
        "checkpoint_dir": "runs/r1/checkpoints/latest",
        "policy_bundle_path": "runs/r1/policies/final.pt",
    }
    service.write_run_spec(experiment.id, value)

    claim = service.claim_run(experiment.id, "r1")

    assert claim.run_spec_path == experiment.workspace_path / "runs" / "r1" / "run-spec.json"


def test_claimed_snapshot_digest_mismatch_is_rejected(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Plan\n", encoding="utf-8")
    service.write_run_spec(experiment.id, _spec(experiment.id))
    claim = service.claim_run(experiment.id, "r1")
    claim.run_spec_path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="snapshot digest mismatch"):
        service.load_run_spec(experiment.id, run_id="r1")


def test_bound_input_change_blocks_claim(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.workspace_path is not None and experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Plan\n", encoding="utf-8")
    input_path = experiment.workspace_path / "runs" / "inputs" / "driver.py"
    input_path.parent.mkdir()
    input_path.write_bytes(b"original")
    value = _spec(experiment.id)
    value["treatment"] = {
        "kind": "decision_context",
        "treatment_id": "test",
        "parameters": {},
        "driver": {"path": "runs/inputs/driver.py", "digest": hashlib.sha256(b"original").hexdigest()},
    }
    service.write_run_spec(experiment.id, value)
    input_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        service.claim_run(experiment.id, "r1")
    assert not (experiment.workspace_path / "runs" / "r1").exists()


def test_caller_authored_complete_local_scenario_is_validated(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.workspace_path is not None
    packaged = Path(__import__("inventory_lab").__file__).parent / "scenarios" / "baseline"
    local = experiment.workspace_path / "scenarios" / "baseline-copy"
    shutil.copytree(packaged, local)
    value = _spec(experiment.id)
    value["scenario"] = {"path": "scenarios/baseline-copy"}
    value["scenario_digest"] = load_scenario(
        ScenarioReference(path="scenarios/baseline-copy"),
        workspace_root=experiment.workspace_path,
    ).digest
    identity = service.write_run_spec(experiment.id, value)
    assert identity["scenario_digest"] == value["scenario_digest"]


def test_entry_symlinks_are_rejected(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.workspace_path is not None and experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Plan\n", encoding="utf-8")
    service.write_run_spec(experiment.id, _spec(experiment.id))
    outside = tmp_path / "outside"
    outside.mkdir()
    (experiment.workspace_path / "runs").rmdir()
    os.symlink(outside, experiment.workspace_path / "runs")
    with pytest.raises(ValueError, match="symlink"):
        service.claim_run(experiment.id, "r1")
    assert list(outside.iterdir()) == []


def test_historical_records_remain_readable_without_workspace_migration(tmp_path: Path) -> None:
    service = _service(tmp_path)
    historical = Experiment(id="historical", name="Old")
    service._registry.save(historical)  # type: ignore[attr-defined]
    assert service.get("historical").workspace_path is None
    with pytest.raises(ValueError, match="Historical experiment"):
        service.load_run_spec("historical")


def test_success_requires_verified_claim_and_preserves_plan(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Test", slug="test")
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Plan\n", encoding="utf-8")
    service.write_run_spec(experiment.id, _spec(experiment.id))
    service.claim_run(experiment.id, "r1")
    assert experiment.workspace_path is not None
    artifact = experiment.workspace_path / "runs" / "r1" / "results.json"
    artifact.write_text("{}\n", encoding="utf-8")
    service.register_run_receipt(
        experiment.id,
        "r1",
        artifact_paths=["runs/r1/results.json"],
    )
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    finalized = service.finalize(
        experiment.id,
        status=ExperimentStatus.SUCCESS,
        report_markdown="# Report",
        kpis=_complete_kpis(),
        claimed_run_id="r1",
    )
    assert finalized.status is ExperimentStatus.SUCCESS
    assert finalized.plan_md_path == experiment.plan_md_path
    assert experiment.plan_md_path.read_text(encoding="utf-8") == "# Plan\n"
