"""Discovery workflow orchestration regressions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import inventory_lab.discovery.runner as runner_module
import inventory_lab.discovery.workflow as workflow_module
import inventory_lab.run as run_module
from inventory_lab.config.experiment import load_experiment
from inventory_lab.discovery.evaluator import load_discovery_config
from inventory_lab.discovery.workflow import (
    CPU_DIAGNOSTIC_TRAINING_EXPERIMENT,
    CPU_DIAGNOSTIC_TRAINING_STAGE,
    DEFAULT_TRAINING_EXPERIMENT,
    DEFAULT_TRAINING_STAGE,
    _load_workflow_target_count_summary,
    _trainable_checkpoint_profile,
    run_discovery_workflow_once,
    workflow_result_success_blocker,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _compute_config(tmp_path: Path, *, device: str) -> Path:
    path = tmp_path / f"compute_{device.replace(':', '_')}.yaml"
    path.write_text(
        yaml.safe_dump({"name": f"test_{device}", "device": device}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_workflow_default_trainable_profile_follows_compute_device(tmp_path: Path) -> None:
    cpu_profile = _trainable_checkpoint_profile(
        REPO_ROOT,
        explicit_training_experiment=None,
        compute_config_path=_compute_config(tmp_path, device="cpu"),
    )
    assert cpu_profile.training_experiment == REPO_ROOT / CPU_DIAGNOSTIC_TRAINING_EXPERIMENT
    assert cpu_profile.stage == CPU_DIAGNOSTIC_TRAINING_STAGE
    assert cpu_profile.reason == "compute_device_cpu"

    cuda_profile = _trainable_checkpoint_profile(
        REPO_ROOT,
        explicit_training_experiment=None,
        compute_config_path=_compute_config(tmp_path, device="cuda"),
    )
    assert cuda_profile.training_experiment == REPO_ROOT / DEFAULT_TRAINING_EXPERIMENT
    assert cuda_profile.stage == DEFAULT_TRAINING_STAGE
    assert cuda_profile.reason == "compute_device_cuda"


def test_cpu_diagnostic_trainable_profile_is_stage_bounded() -> None:
    discovery = load_discovery_config(REPO_ROOT / "configs/discovery/baseline.yaml")
    stage = discovery.trainable.stages[CPU_DIAGNOSTIC_TRAINING_STAGE]
    experiment = load_experiment(REPO_ROOT / CPU_DIAGNOSTIC_TRAINING_EXPERIMENT)

    steps_per_rollout = experiment.simulator.num_envs * experiment.training.training.rollout_length
    assert stage.gate_name == "ts1_search_ranking"
    assert stage.checkpoint_selection_metric == "latest_env_steps"
    assert stage.min_total_steps == steps_per_rollout
    assert experiment.training.training.total_steps == steps_per_rollout
    assert experiment.training.policy.hidden_sizes == [256, 256]
    assert experiment.simulator.episode_horizon == 90


def test_workflow_target_count_summary_reads_persisted_nn_progress(tmp_path: Path) -> None:
    run_dir = tmp_path / "workflow_run"
    run_dir.mkdir()
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "nn_study_progress": {
                    "schema_version": 1,
                    "target_nn_candidates": 10,
                    "completed_count": 9,
                    "attempted_count": 9,
                    "failed_attempt_count": 0,
                    "remaining_count": 1,
                    "target_satisfied": False,
                    "completed_node_ids": [f"candidate_{index}" for index in range(9)],
                    "attempted_failed_node_ids": [],
                    "non_counting_node_ids": ["builtin_no_order"],
                    "candidates": [],
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    summary = _load_workflow_target_count_summary(run_dir)

    assert summary.artifact_backed is True
    assert summary.source_path == run_dir / "run_summary.json"
    assert summary.target_nn_candidates == 10
    assert summary.completed_nn_candidates == 9
    assert summary.remaining_nn_candidates == 1
    assert summary.non_counting_candidates == 1
    assert summary.target_nn_candidates_satisfied is False
    assert (
        workflow_result_success_blocker(
            SimpleNamespace(
                classification="completed_no_winner",
                target_count_summary=summary,
            )
        )
        == "workflow NN target count is unsatisfied (9/10 completed TS1 neural candidates)"
    )


def test_workflow_success_contract_requires_artifact_backed_target_summary(
    tmp_path: Path,
) -> None:
    summary = _load_workflow_target_count_summary(tmp_path / "missing_run")

    assert summary.artifact_backed is False
    assert "run_summary.json missing" in str(summary.error)
    assert workflow_result_success_blocker(
        SimpleNamespace(
            classification="completed_no_winner",
            target_count_summary=summary,
        )
    ) == "workflow NN target count evidence is not artifact-backed: run_summary.json missing"


def test_workflow_iterates_agentic_candidate_production_to_nn_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "workflow_run"
    discovery_yaml = tmp_path / "discovery.yaml"
    discovery_yaml.write_text("name: fixture\n", encoding="utf-8")
    training_experiment = tmp_path / "training.yaml"
    training_experiment.write_text("name: fixture_training\n", encoding="utf-8")
    implemented_packets: list[str] = []
    planned_counts: list[int] = []
    runner_counts: list[int] = []

    monkeypatch.setattr(
        workflow_module,
        "_run_contract_preflight",
        lambda *_args, **_kwargs: SimpleNamespace(status="passed"),
    )
    monkeypatch.setattr(
        workflow_module,
        "_run_optional_selection_step",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        run_module,
        "run_discover_review",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        run_module,
        "run_discover_evaluate",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        run_module,
        "run_discover_baseline",
        lambda *_args, **_kwargs: SimpleNamespace(
            baseline_pack_path=run_dir / "baseline" / "baseline_evidence_pack.json"
        ),
    )
    monkeypatch.setattr(run_module, "run_discover_suggest", lambda *_args, **_kwargs: None)

    def _fake_plan(*_args, **kwargs):
        materialization_count = int(kwargs["candidate_budget"])
        planned_counts.append(materialization_count)
        bundles = [
            SimpleNamespace(
                task_packet=SimpleNamespace(task_packet_id=f"task_{len(planned_counts)}_{index}"),
                task_packet_path=(
                    run_dir
                    / "task_packets"
                    / f"task_{len(planned_counts)}_{index}.json"
                ),
            )
            for index in range(materialization_count)
        ]
        return SimpleNamespace(
            task_packet_bundle=bundles[-1],
            task_packet_bundles=bundles,
        )

    def _fake_implement(*_args, **kwargs):
        implemented_packets.append(str(kwargs["task_packet"]))
        return SimpleNamespace(handoff_path=run_dir / "implementation" / "handoff.json")

    def _fake_runner(*_args, **_kwargs):
        completed = min(10, len(implemented_packets))
        runner_counts.append(completed)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_summary.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "nn_study_progress": {
                        "schema_version": 1,
                        "target_nn_candidates": 10,
                        "completed_count": completed,
                        "attempted_count": completed,
                        "failed_attempt_count": 0,
                        "remaining_count": max(0, 10 - completed),
                        "target_satisfied": completed >= 10,
                        "completed_node_ids": [
                            f"agent_candidate_{index}" for index in range(completed)
                        ],
                        "attempted_failed_node_ids": [],
                        "non_counting_node_ids": ["builtin_no_order"],
                        "candidates": [],
                    },
                    "automation_controls": {
                        "stop_conditions": {
                            "controller_stop_reason": (
                                "target_nn_candidates_satisfied"
                                if completed >= 10
                                else "continue"
                            )
                        }
                    },
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (run_dir / "search_controller.json").write_text(
            json.dumps(
                {
                    "stop_decision": {
                        "reason": (
                            "target_nn_candidates_satisfied"
                            if completed >= 10
                            else "continue"
                        )
                    }
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(
            summary_path=run_dir / "run_summary.json",
            search_controller_path=run_dir / "search_controller.json",
        )

    monkeypatch.setattr(run_module, "run_discover_plan_candidates", _fake_plan)
    monkeypatch.setattr(run_module, "run_discover_implement_candidate", _fake_implement)
    monkeypatch.setattr(
        run_module,
        "run_discover_trainable_checkpoint",
        lambda *_args, **_kwargs: SimpleNamespace(workflow_record_path=run_dir / "trainable.json"),
    )
    monkeypatch.setattr(run_module, "run_discovery_runner", _fake_runner)
    monkeypatch.setattr(run_module, "run_discover_analyze", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner_module, "run_ts2_pass_through", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        run_module,
        "run_discover_final_report",
        lambda *_args, **_kwargs: SimpleNamespace(
            report_path=run_dir / "final_report" / "final_report.json",
            markdown_path=run_dir / "final_report" / "final_report.md",
            report=SimpleNamespace(classification="completed_no_winner", candidates=[]),
        ),
    )

    result = run_discovery_workflow_once(
        discovery_yaml,
        output=run_dir,
        run_docs_check=False,
        idea_ids=["idea_a"],
        candidate_budget=4,
        training_experiment=training_experiment,
    )

    assert planned_counts == [4, 4, 2]
    assert len(implemented_packets) == 10
    assert runner_counts == [4, 8, 10]
    assert result.target_nn_candidates_satisfied is True
    assert result.target_count_summary.completed_nn_candidates == 10
    assert any(step.name == "plan_candidates_02" for step in result.steps)
