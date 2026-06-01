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
    DEFAULT_CONTRACT_CHECK_OUTPUT,
    DEFAULT_TRAINING_EXPERIMENT,
    DEFAULT_TRAINING_STAGE,
    DiscoveryWorkflowError,
    _load_workflow_target_count_summary,
    _trainable_checkpoint_profile,
    run_discovery_workflow_once,
    workflow_result_success_blocker,
    workflow_success_contract,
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
                    "target_nn_candidates": 5,
                    "completed_count": 4,
                    "attempted_count": 4,
                    "failed_attempt_count": 0,
                    "remaining_count": 1,
                    "target_satisfied": False,
                    "completed_node_ids": [f"candidate_{index}" for index in range(4)],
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
    assert summary.target_nn_candidates == 5
    assert summary.completed_nn_candidates == 4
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
        == "workflow NN target count is unsatisfied (4/5 completed TS1 neural candidates)"
    )


def test_workflow_success_contract_probe_names_artifact_backed_fields() -> None:
    contract = workflow_success_contract()

    assert contract["contract_preflight_output"] == DEFAULT_CONTRACT_CHECK_OUTPUT.as_posix()
    assert contract["artifact_backed_field"] == "artifact_backed"
    assert contract["target_satisfied_field"] == "target_nn_candidates_satisfied"
    assert contract["blocked_final_report_classifications"] == (
        "blocked_artifact_contract",
        "blocked_environment",
    )


def test_workflow_success_contract_requires_artifact_backed_target_summary(
    tmp_path: Path,
) -> None:
    summary = _load_workflow_target_count_summary(tmp_path / "missing_run")

    assert summary.artifact_backed is False
    assert "run_summary.json missing" in str(summary.error)
    assert (
        workflow_result_success_blocker(
            SimpleNamespace(
                classification="completed_no_winner",
                target_count_summary=summary,
            )
        )
        == "workflow NN target count evidence is not artifact-backed: run_summary.json missing"
    )


def test_workflow_iterates_agentic_candidate_production_to_nn_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "workflow_run"
    discovery_yaml = REPO_ROOT / "configs/discovery/baseline.yaml"
    training_experiment = tmp_path / "training.yaml"
    training_experiment.write_text("name: fixture_training\n", encoding="utf-8")
    implemented_packets: list[str] = []
    planned_counts: list[int] = []
    runner_counts: list[int] = []
    runner_budget_caps: list[int | None] = []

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
                    run_dir / "task_packets" / f"task_{len(planned_counts)}_{index}.json"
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

    def _fake_runner(*_args, **kwargs):
        runner_budget_caps.append(kwargs.get("max_candidates"))
        completed = min(5, len(implemented_packets))
        runner_counts.append(completed)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "candidate_store.json").write_text(
            json.dumps(
                [
                    {
                        "node_id": f"agent_candidate_{index}",
                        "status": "passed",
                    }
                    for index in range(completed)
                ],
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (run_dir / "run_summary.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "nn_study_progress": {
                        "schema_version": 1,
                        "target_nn_candidates": 5,
                        "completed_count": completed,
                        "attempted_count": completed,
                        "failed_attempt_count": 0,
                        "remaining_count": max(0, 5 - completed),
                        "target_satisfied": completed >= 5,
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
                                if completed >= 5
                                else "candidate_budget_reached"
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
                            if completed >= 5
                            else "candidate_budget_reached"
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

    assert planned_counts == [4, 1]
    assert runner_budget_caps == [4, 5]
    assert len(implemented_packets) == 5
    assert runner_counts == [4, 5]
    assert result.target_nn_candidates_satisfied is True
    assert result.target_count_summary.completed_nn_candidates == 5
    assert any(step.name == "plan_candidates_02" for step in result.steps)


def test_no_resume_preflights_preserves_report_and_cleans_generated_run_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "workflow_run"
    stale_prompt_dir = run_dir / "prompts"
    stale_context_dir = run_dir / "context"
    stale_task_dir = run_dir / "task_packets"
    stale_trace_dir = run_dir / "deep_agents" / "traces"
    stale_promotion_dir = run_dir / "evaluations" / "candidate_a"
    for path in (
        stale_prompt_dir,
        stale_context_dir,
        stale_task_dir,
        stale_trace_dir,
        stale_promotion_dir,
    ):
        path.mkdir(parents=True)
    (stale_prompt_dir / "prompt_stale.md").write_text(
        "stale prompt without governance-critical leak markers\n",
        encoding="utf-8",
    )
    (stale_context_dir / "context_pack.json").write_text('{"stale": true}\n', encoding="utf-8")
    (stale_task_dir / "task_stale.json").write_text('{"stale": true}\n', encoding="utf-8")
    (stale_trace_dir / "bad.jsonl").write_text("{}\n", encoding="utf-8")
    (stale_promotion_dir / "score.json").write_text(
        json.dumps({"schema_version": 1, "seed_split": "promotion"}),
        encoding="utf-8",
    )
    protected_note = run_dir / "operator_note.txt"
    protected_note.write_text("keep this operator note\n", encoding="utf-8")
    contract_output = run_dir / "contract_checks" / "preflight.json"
    training_experiment = tmp_path / "training.yaml"
    training_experiment.write_text("name: fixture_training\n", encoding="utf-8")

    monkeypatch.setattr(
        workflow_module,
        "_run_optional_selection_step",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(run_module, "run_discover_review", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run_module, "run_discover_evaluate", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        run_module,
        "run_discover_baseline",
        lambda *_args, **_kwargs: SimpleNamespace(
            baseline_pack_path=run_dir / "baseline" / "baseline_evidence_pack.json"
        ),
    )
    monkeypatch.setattr(run_module, "run_discover_suggest", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        run_module,
        "run_discover_plan_candidates",
        lambda *_args, **_kwargs: SimpleNamespace(
            task_packet_bundle=SimpleNamespace(
                task_packet_path=run_dir / "task_packets" / "task_new.json"
            ),
            task_packet_bundles=[
                SimpleNamespace(task_packet_path=run_dir / "task_packets" / "task_new.json")
            ],
        ),
    )
    monkeypatch.setattr(
        run_module,
        "run_discover_implement_candidate",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        run_module,
        "run_discover_trainable_checkpoint",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )

    def _fake_runner(*_args, **_kwargs):
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_summary.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "nn_study_progress": {
                        "schema_version": 1,
                        "target_nn_candidates": 5,
                        "completed_count": 5,
                        "attempted_count": 5,
                        "failed_attempt_count": 0,
                        "remaining_count": 0,
                        "target_satisfied": True,
                        "completed_node_ids": [f"agent_candidate_{index}" for index in range(5)],
                        "attempted_failed_node_ids": [],
                        "non_counting_node_ids": [],
                        "candidates": [],
                    },
                    "automation_controls": {
                        "stop_conditions": {
                            "controller_stop_reason": "target_nn_candidates_satisfied"
                        }
                    },
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (run_dir / "search_controller.json").write_text(
            '{"stop_decision": {"reason": "target_nn_candidates_satisfied"}}\n',
            encoding="utf-8",
        )
        return SimpleNamespace(
            summary_path=run_dir / "run_summary.json",
            search_controller_path=run_dir / "search_controller.json",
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
        REPO_ROOT / "configs/discovery/baseline.yaml",
        output=run_dir,
        contract_check_output=contract_output,
        run_docs_check=False,
        resume=False,
        idea_ids=["idea_a"],
        candidate_budget=1,
        training_experiment=training_experiment,
    )

    journal_report = (
        run_dir.parent / "repair_workflows" / "contract_checks" / "workflow_run_preflight.json"
    )
    preflight_payload = json.loads(journal_report.read_text(encoding="utf-8"))
    cleanup_step = next(step for step in result.steps if step.name == "clean_no_resume_run_dir")

    assert preflight_payload["run_dir"] == str(run_dir)
    assert preflight_payload["next_action"] == "clean_regenerate"
    assert "CONTEXT_PACK_ARTIFACT_INVALID" in {
        item["code"] for item in preflight_payload["diagnostics"]
    }
    assert journal_report.exists()
    assert not contract_output.exists()
    assert not stale_prompt_dir.exists()
    assert not stale_context_dir.exists()
    assert not stale_task_dir.exists()
    assert not stale_trace_dir.exists()
    assert not stale_promotion_dir.exists()
    assert protected_note.read_text(encoding="utf-8") == "keep this operator note\n"
    assert "operator_note.txt" in cleanup_step.details["preserved"]


def test_no_resume_preflight_blocks_seed_leaks_before_cleanup(tmp_path: Path) -> None:
    run_dir = tmp_path / "workflow_run"
    stale_prompt_dir = run_dir / "prompts"
    stale_prompt_dir.mkdir(parents=True)
    (stale_prompt_dir / "prompt_stale.md").write_text(
        "candidate-visible prompt leaked hidden seed 2101\n",
        encoding="utf-8",
    )
    contract_output = run_dir / "contract_checks" / "preflight.json"

    with pytest.raises(DiscoveryWorkflowError) as exc_info:
        run_discovery_workflow_once(
            REPO_ROOT / "configs/discovery/baseline.yaml",
            output=run_dir,
            contract_check_output=contract_output,
            run_docs_check=False,
            resume=False,
            idea_ids=["idea_a"],
            candidate_budget=1,
        )

    preflight_payload = json.loads(contract_output.read_text(encoding="utf-8"))
    diagnostic = next(
        item
        for item in preflight_payload["diagnostics"]
        if item["code"] == "PLANNING_ARTIFACT_HIDDEN_SEED_LEAK"
    )
    assert "contract_preflight failed" in str(exc_info.value)
    assert diagnostic["classification_impact"] == "blocked_artifact_contract"
    assert diagnostic["repair_action"] == "clean_regenerate"
    assert stale_prompt_dir.exists()
