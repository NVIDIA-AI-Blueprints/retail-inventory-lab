"""Tests for the CLI and run module (Phase 4A).

Covers:
- CLI help output (all commands present)
- validate command: passes on valid config, fails on bad config
- baseline command: smoke test on small scenario
- sweep command: prints stub message
- run_validate: returns ExperimentConfig
- run_baseline: returns MonteCarloResult with expected KPIs
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from inventory_lab.cli import app
from inventory_lab.config.experiment import ExperimentConfig

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
EXPERIMENT_YAML = CONFIGS_DIR / "experiments" / "baseline_experiment.yaml"
CPU_EXPERIMENT_YAML = (
    Path(__file__).resolve().parents[1] / "fixtures" / ("experiment_eval_trained_policy.yaml")
)
DISCOVERY_YAML = CONFIGS_DIR / "discovery" / "baseline.yaml"

runner = CliRunner()


def _workflow_target_summary(
    *,
    completed: int = 10,
    target: int = 10,
    artifact_backed: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        source_path=Path("artifacts/discovery/ts1_run/run_summary.json"),
        artifact_backed=artifact_backed,
        target_nn_candidates=target,
        completed_nn_candidates=completed,
        attempted_nn_candidates=completed,
        failed_attempt_count=0,
        remaining_nn_candidates=max(0, target - completed),
        non_counting_candidates=0,
        target_nn_candidates_satisfied=artifact_backed and completed >= target,
        error=None if artifact_backed else "fixture missing NNStudyProgress",
    )


# ---------------------------------------------------------------------------
# CLI help / structure
# ---------------------------------------------------------------------------


class TestCLIHelp:
    """CLI displays help and lists all commands."""

    def test_help_shows_all_commands(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        for cmd in (
            "validate",
            "validate-multinode",
            "baseline",
            "train",
            "evaluate",
            "discover-contract-check",
            "discover-baseline",
            "discover-evaluate",
            "discover-suggest",
            "discover-plan-candidates",
            "discover-implement-candidate",
            "discover-trainable-checkpoint",
            "discover-run",
            "discover-analyze",
            "discover-human-decision",
            "discover-select-candidate",
            "discover-promote",
            "discover-workflow-once",
            "discover-until-winner",
            "artifact-browser",
            "dashboard",
            "sweep",
        ):
            assert cmd in result.stdout

    def test_validate_help(self) -> None:
        result = runner.invoke(app, ["validate", "--help"])
        assert result.exit_code == 0
        assert "experiment" in result.stdout.lower()

    def test_validate_multinode_help(self) -> None:
        result = runner.invoke(app, ["validate-multinode", "--help"])
        assert result.exit_code == 0
        assert "output-dir" in result.stdout.lower()

    def test_baseline_help(self) -> None:
        result = runner.invoke(app, ["baseline", "--help"])
        assert result.exit_code == 0
        assert "experiment" in result.stdout.lower()

    def test_train_help(self) -> None:
        result = runner.invoke(app, ["train", "--help"])
        assert result.exit_code == 0

    def test_evaluate_help(self) -> None:
        result = runner.invoke(app, ["evaluate", "--help"])
        assert result.exit_code == 0
        assert "checkpoint" in result.stdout.lower()

    def test_discover_evaluate_help(self) -> None:
        result = runner.invoke(app, ["discover-evaluate", "--help"])
        assert result.exit_code == 0
        assert "candidate" in result.stdout.lower()
        assert "single-gate" in result.stdout.lower()

    def test_discover_contract_check_help(self) -> None:
        result = runner.invoke(app, ["discover-contract-check", "--help"])
        assert result.exit_code == 0
        assert "offline" in result.stdout.lower()
        assert "run-dir" in result.stdout.lower()
        assert "output" in result.stdout.lower()
        assert "format" in result.stdout.lower()

    def test_discover_contract_check_writes_json_report(self, tmp_path: Path) -> None:
        output = tmp_path / "contract_check.json"

        result = runner.invoke(
            app,
            [
                "discover-contract-check",
                str(DISCOVERY_YAML),
                "--format",
                "json",
                "--output",
                str(output),
            ],
        )

        assert result.exit_code == 0
        stdout_payload = json.loads(result.stdout)
        file_payload = json.loads(output.read_text(encoding="utf-8"))
        assert stdout_payload == file_payload
        assert stdout_payload["command"] == "discover-contract-check"
        assert stdout_payload["status"] == "passed"
        assert stdout_payload["diagnostics"] == []

    def test_discover_baseline_help(self) -> None:
        result = runner.invoke(app, ["discover-baseline", "--help"])
        assert result.exit_code == 0
        assert "baseline" in result.stdout.lower()

    def test_discover_run_help(self) -> None:
        result = runner.invoke(app, ["discover-run", "--help"])
        assert result.exit_code == 0
        assert "max-candidates" in result.stdout.lower()
        assert "candidate-budget" in result.stdout.lower()
        assert "automation-level" in result.stdout.lower()
        assert "wall-clock-budget-sec" in result.stdout.lower()
        assert "gpu-hour-budget" in result.stdout.lower()
        assert "batch-size" in result.stdout.lower()
        assert "planning-interval" in result.stdout.lower()
        assert "single-gate" in result.stdout.lower()
        assert "max-failure-rate" in result.stdout.lower()
        assert "max-repeated-failures" in result.stdout.lower()
        assert "max-no-improvement-batches" in result.stdout.lower()
        assert "max-workers" in result.stdout.lower()

    def test_discover_suggest_help(self) -> None:
        result = runner.invoke(app, ["discover-suggest", "--help"])
        assert result.exit_code == 0
        assert "idea-budget" in result.stdout.lower()
        assert "agent-workflow-config" in result.stdout.lower()
        assert "deep agents" in result.stdout.lower()

    def test_discover_suggest_agent_workflow_config_is_passed_through(
        self,
        tmp_path: Path,
    ) -> None:
        workflow_config = CONFIGS_DIR / "discovery" / "deep_agents" / "suggest.yaml"
        suggest_result = SimpleNamespace(
            ideas=[SimpleNamespace(idea_id="idea_001")],
            index_path=tmp_path / "run" / "ideas" / "index.jsonl",
        )
        with patch("inventory_lab.run.run_discover_suggest", return_value=suggest_result) as run:
            result = runner.invoke(
                app,
                [
                    "discover-suggest",
                    str(DISCOVERY_YAML),
                    "--output",
                    str(tmp_path / "run"),
                    "--agent-workflow-config",
                    str(workflow_config),
                ],
            )

        assert result.exit_code == 0
        kwargs = run.call_args.kwargs
        assert kwargs["agent_workflow_config"] == workflow_config

    def test_discover_plan_candidates_help(self) -> None:
        result = runner.invoke(app, ["discover-plan-candidates", "--help"])
        assert result.exit_code == 0
        assert "candidate-budget" in result.stdout.lower()
        assert "agent-workflow-config" in result.stdout.lower()
        assert "agent-runtime workflow" in result.stdout.lower()

    def test_discover_implement_candidate_help(self) -> None:
        result = runner.invoke(app, ["discover-implement-candidate", "--help"])
        assert result.exit_code == 0
        assert "task-packet" in result.stdout.lower()
        assert "run-dir" in result.stdout.lower()
        assert "agent-workflow-config" in result.stdout.lower()
        assert "agent-runtime workflow" in result.stdout.lower()

    def test_discover_trainable_checkpoint_help(self) -> None:
        result = runner.invoke(app, ["discover-trainable-checkpoint", "--help"])
        assert result.exit_code == 0
        assert "ts1_ranking_training" in result.stdout
        assert "training-experiment" in result.stdout.lower()
        assert "run-dir" in result.stdout.lower()

    def test_discover_promote_help(self) -> None:
        result = runner.invoke(app, ["discover-promote", "--help"])
        assert result.exit_code == 0
        assert "candidate" in result.stdout.lower()
        assert "allow-blocked" in result.stdout.lower()
        assert "agent-workflow-config" in result.stdout.lower()
        assert "agent-runtime workflow" in result.stdout.lower()

    def test_discover_select_candidate_help(self) -> None:
        result = runner.invoke(app, ["discover-select-candidate", "--help"])
        assert result.exit_code == 0
        assert "eligibility" in result.stdout.lower()
        assert "promotion-reviewed" in result.stdout.lower()
        assert "ts2-finalist" in result.stdout.lower()
        assert "candidate-ref" in result.stdout.lower()

    def test_discover_promote_allow_blocked_exits_zero(self, tmp_path: Path) -> None:
        blocked_result = SimpleNamespace(
            artifact=SimpleNamespace(status="blocked"),
            review_artifact_path=tmp_path / "champion_review.json",
            pr_body_path=tmp_path / "champion_pr.md",
        )
        with patch("inventory_lab.run.run_discovery_promote", return_value=blocked_result):
            result = runner.invoke(
                app,
                [
                    "discover-promote",
                    str(tmp_path),
                    "candidate_001",
                    "--allow-blocked",
                ],
            )
        assert result.exit_code == 0
        assert "blocked" in result.stdout.lower()

    def test_discover_promote_blocked_exits_nonzero_by_default(self, tmp_path: Path) -> None:
        blocked_result = SimpleNamespace(
            artifact=SimpleNamespace(status="blocked"),
            review_artifact_path=tmp_path / "champion_review.json",
            pr_body_path=tmp_path / "champion_pr.md",
        )
        with patch("inventory_lab.run.run_discovery_promote", return_value=blocked_result):
            result = runner.invoke(app, ["discover-promote", str(tmp_path), "candidate_001"])
        assert result.exit_code == 1
        assert "blocked" in result.stdout.lower()

    def test_discover_analyze_help(self) -> None:
        result = runner.invoke(app, ["discover-analyze", "--help"])
        assert result.exit_code == 0
        assert "all-evaluated" in result.stdout.lower()
        assert "agent-workflow-config" in result.stdout.lower()
        assert "agent-runtime workflow" in result.stdout.lower()
        assert "deep agents" in result.stdout.lower()

    def test_discover_human_decision_help(self) -> None:
        result = runner.invoke(app, ["discover-human-decision", "--help"])
        assert result.exit_code == 0
        assert "decision" in result.stdout.lower()
        assert "reviewer" in result.stdout.lower()

    def test_discover_human_decision_rejects_invalid_decision(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            [
                "discover-human-decision",
                str(tmp_path),
                "candidate_001",
                "--decision",
                "approved",
                "--reviewer",
                "reviewer",
                "--rationale",
                "reviewed",
            ],
        )
        assert result.exit_code != 0
        assert "accepted" in result.output
        assert "rejected" in result.output

    def test_discover_workflow_once_help(self) -> None:
        result = runner.invoke(app, ["discover-workflow-once", "--help"])
        help_text = " ".join(result.stdout.lower().split())
        assert result.exit_code == 0
        assert "candidate-budget" in help_text
        assert "max-candidates" in help_text
        assert "total evaluated candidates" in help_text
        assert "completed ts1 neural-network candidate target" not in help_text
        assert "contract-check-output" in help_text
        assert "skip-docs-check" in help_text

    def test_discover_until_winner_help(self) -> None:
        result = runner.invoke(app, ["discover-until-winner", "--help"])
        assert result.exit_code == 0
        assert "output-root" in result.stdout.lower()
        assert "max-attempts" in result.stdout.lower()

    def test_discover_workflow_once_calls_runner(self, tmp_path: Path) -> None:
        workflow_result = SimpleNamespace(
            final_report_path=tmp_path / "run" / "final_report" / "final_findings_report.json",
            markdown_report_path=tmp_path / "run" / "final_report" / "final_findings_report.md",
            classification="completed_no_winner",
            winner_found=False,
            winner_candidate_ids=[],
            steps=[],
            target_count_summary=_workflow_target_summary(),
        )
        with patch(
            "inventory_lab.run.run_discovery_workflow_once",
            return_value=workflow_result,
        ) as mock_run:
            result = runner.invoke(
                app,
                [
                    "discover-workflow-once",
                    str(DISCOVERY_YAML),
                    "--output",
                    str(tmp_path / "run"),
                    "--max-candidates",
                    "3",
                    "--max-workers",
                    "2",
                    "--idea-id",
                    "idea_001",
                    "--skip-docs-check",
                    "--no-resume",
                ],
            )

        assert result.exit_code == 0
        assert mock_run.called
        assert Path(mock_run.call_args.args[0]) == DISCOVERY_YAML
        assert mock_run.call_args.kwargs["output"] == tmp_path / "run"
        assert mock_run.call_args.kwargs["max_candidates"] == 3
        assert mock_run.call_args.kwargs["max_workers"] == 2
        assert mock_run.call_args.kwargs["idea_ids"] == ["idea_001"]
        assert mock_run.call_args.kwargs["training_experiment"] is None
        assert mock_run.call_args.kwargs["run_docs_check"] is False
        assert mock_run.call_args.kwargs["resume"] is False
        assert "No candidate beat" in result.stdout

    def test_discover_workflow_once_uses_config_candidate_budget_by_default(
        self,
        tmp_path: Path,
    ) -> None:
        workflow_result = SimpleNamespace(
            final_report_path=tmp_path / "run" / "final_report" / "final_findings_report.json",
            markdown_report_path=tmp_path / "run" / "final_report" / "final_findings_report.md",
            classification="completed_no_winner",
            winner_found=False,
            winner_candidate_ids=[],
            steps=[],
            target_count_summary=_workflow_target_summary(),
        )
        with patch(
            "inventory_lab.run.run_discovery_workflow_once",
            return_value=workflow_result,
        ) as mock_run:
            result = runner.invoke(
                app,
                [
                    "discover-workflow-once",
                    str(DISCOVERY_YAML),
                    "--output",
                    str(tmp_path / "run"),
                    "--skip-docs-check",
                ],
            )

        assert result.exit_code == 0
        assert mock_run.call_args.kwargs["max_candidates"] is None

    @pytest.mark.parametrize(
        "classification",
        ["blocked_environment", "blocked_artifact_contract"],
    )
    def test_discover_workflow_once_exits_nonzero_for_blocked_final_report(
        self,
        tmp_path: Path,
        classification: str,
    ) -> None:
        workflow_result = SimpleNamespace(
            final_report_path=tmp_path / "run" / "final_report" / "final_findings_report.json",
            markdown_report_path=tmp_path / "run" / "final_report" / "final_findings_report.md",
            classification=classification,
            winner_found=False,
            winner_candidate_ids=[],
            steps=[],
            target_count_summary=_workflow_target_summary(),
        )
        with patch(
            "inventory_lab.run.run_discovery_workflow_once",
            return_value=workflow_result,
        ):
            result = runner.invoke(
                app,
                [
                    "discover-workflow-once",
                    str(DISCOVERY_YAML),
                    "--output",
                    str(tmp_path / "run"),
                    "--skip-docs-check",
                ],
            )

        assert result.exit_code == 1
        assert "success contract unsatisfied" in result.stdout.lower()
        assert classification in result.stdout

    def test_discover_workflow_once_exits_nonzero_when_nn_target_unsatisfied(
        self,
        tmp_path: Path,
    ) -> None:
        workflow_result = SimpleNamespace(
            final_report_path=tmp_path / "run" / "final_report" / "final_findings_report.json",
            markdown_report_path=tmp_path / "run" / "final_report" / "final_findings_report.md",
            classification="completed_no_winner",
            winner_found=False,
            winner_candidate_ids=[],
            steps=[],
            target_count_summary=_workflow_target_summary(completed=9),
        )
        with patch(
            "inventory_lab.run.run_discovery_workflow_once",
            return_value=workflow_result,
        ):
            result = runner.invoke(
                app,
                [
                    "discover-workflow-once",
                    str(DISCOVERY_YAML),
                    "--output",
                    str(tmp_path / "run"),
                    "--skip-docs-check",
                ],
            )

        assert result.exit_code == 1
        assert "9/10 completed" in result.stdout
        assert "success contract unsatisfied" in result.stdout.lower()

    def test_discover_until_winner_returns_nonzero_when_bounded_without_winner(
        self,
        tmp_path: Path,
    ) -> None:
        workflow_result = SimpleNamespace(
            status="max_attempts_exhausted",
            attempts=[
                SimpleNamespace(
                    final_report_path=tmp_path
                    / "attempt_001"
                    / "final_report"
                    / "final_findings_report.json",
                    markdown_report_path=tmp_path
                    / "attempt_001"
                    / "final_report"
                    / "final_findings_report.md",
                    classification="completed_no_winner",
                    winner_found=False,
                    winner_candidate_ids=[],
                    steps=[],
                    target_count_summary=_workflow_target_summary(),
                )
            ],
            winner_candidate_ids=[],
        )
        workflow_result.final_attempt = workflow_result.attempts[-1]
        with patch(
            "inventory_lab.run.run_discovery_until_winner",
            return_value=workflow_result,
        ) as mock_run:
            result = runner.invoke(
                app,
                [
                    "discover-until-winner",
                    str(DISCOVERY_YAML),
                    "--output-root",
                    str(tmp_path),
                    "--max-attempts",
                    "1",
                    "--skip-docs-check",
                ],
            )

        assert result.exit_code == 1
        assert mock_run.called
        assert mock_run.call_args.kwargs["output_root"] == tmp_path
        assert mock_run.call_args.kwargs["max_attempts"] == 1
        assert mock_run.call_args.kwargs["training_experiment"] is None
        assert "No TS1+TS2 baseline winner" in result.stdout

    def test_artifact_browser_help(self) -> None:
        result = runner.invoke(app, ["artifact-browser", "--help"])
        assert result.exit_code == 0
        assert "artifact" in result.stdout.lower()

    def test_dashboard_help(self) -> None:
        result = runner.invoke(app, ["dashboard", "--help"])
        assert result.exit_code == 0
        assert "port" in result.stdout.lower()
        assert "context-dir" in result.stdout.lower()

    def test_sweep_help(self) -> None:
        result = runner.invoke(app, ["sweep", "--help"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# discover-run command
# ---------------------------------------------------------------------------


class TestDiscoverRunCommand:
    """discover-run forwards additive automation controls to the runner."""

    def test_discovery_baseline_exposes_neural_search_and_smoke_probe_contract(self) -> None:
        from inventory_lab.discovery.evaluator import load_discovery_config
        from inventory_lab.discovery.models import BaselineEvidencePack

        config = load_discovery_config(DISCOVERY_YAML)

        assert config.candidate.policy_search_representations == [
            "centralized_mlp",
            "decentralized_mlp",
            "gnn_policy",
            "action_scale_probe",
        ]
        assert {"centralized_mlp", "decentralized_mlp", "gnn_policy"}.issubset(
            set(config.candidate.representations)
        )
        assert "agent_candidate" in config.candidate.implementation_mechanisms
        assert "action_scale_probe" in config.candidate.representations
        assert "action_scale_probe" in config.candidate.implementation_mechanisms
        assert "raw_representation" in config.candidate.action_formats
        assert config.trainable.enabled is True
        assert config.trainable.stages["trainable_smoke"].ranking_eligible is False
        assert config.trainable.stages["ts1_ranking_training"].ranking_eligible is True
        assert config.baseline_evidence["baseline_smoke"].ranking_eligible is False
        assert (
            config.baseline_evidence["baseline_smoke"].candidate_context_role
            == "non_ranking_smoke_wiring_evidence"
        )
        assert config.baseline_evidence["ts1_search_ranking"].ranking_eligible is True
        assert (
            config.baseline_evidence["ts1_search_ranking"].candidate_context_role
            == "ts1_search_ranking_baseline_context"
        )

        smoke_pack = BaselineEvidencePack.model_validate(
            {
                "baseline_pack_id": "baseline_pack_smoke",
                "created_at": "2026-05-23T00:00:00Z",
                "objective": {"primary_metric": "mean_total_cost"},
                "constraints": {"simulator_source_of_truth": True},
                "scenario": "test_structure_1",
                "scenario_config_snapshot_path": "baseline/resolved_config.json",
                "baseline_policy_ref": "configs/policies/ss_policy.yaml",
                "baseline_policy_kind": "sS",
                "allowed_mutation_surface": ["candidate_policy"],
                "evaluation_budget": {
                    "gate": "baseline_smoke",
                    "gate_kind": "baseline_smoke",
                },
                "seed_split_summaries": {"search": {"candidate_visible": True}},
                "metrics": {"mean_total_cost": 1.0},
                "component_kpis": {"fill_rate": 1.0},
                "commands": [{"name": "discover-baseline"}],
                "artifact_paths": {"score": "baseline/score.json"},
                "baseline_policy_hash": "hash-baseline",
                "resolved_config_hash": "hash-config",
                "score_hash": "hash-score",
                "pack_hash": "hash-pack",
            }
        )
        assert smoke_pack.gate_name == "baseline_smoke"
        assert smoke_pack.ranking_eligible is False
        assert smoke_pack.candidate_context_role == "non_ranking_smoke_wiring_evidence"

        ts1_payload = smoke_pack.model_dump(mode="json")
        ts1_payload.update(
            {
                "baseline_pack_id": "baseline_pack_ts1",
                "evaluation_budget": {
                    "gate": "ts1_search_ranking",
                    "gate_kind": "ts1_search_ranking",
                },
                "gate_name": "",
                "purpose": "",
                "candidate_context_role": "",
            }
        )
        ts1_payload.pop("ranking_eligible")
        ts1_pack = BaselineEvidencePack.model_validate(ts1_payload)
        assert ts1_pack.gate_name == "ts1_search_ranking"
        assert ts1_pack.ranking_eligible is True
        assert ts1_pack.candidate_context_role == "ts1_search_ranking_baseline_context"

    def test_discover_run_passes_automation_overrides(self, tmp_path: Path) -> None:
        summary_path = tmp_path / "run_summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "nn_study_progress": {
                        "completed_count": 0,
                        "target_nn_candidates": 10,
                    }
                }
            ),
            encoding="utf-8",
        )
        with patch("inventory_lab.run.run_discovery_runner") as mock_run:
            mock_run.return_value = SimpleNamespace(
                nodes=[],
                summary_path=summary_path,
            )
            result = runner.invoke(
                app,
                [
                    "discover-run",
                    str(DISCOVERY_YAML),
                    "--output",
                    str(tmp_path / "run"),
                    "--candidate-budget",
                    "7",
                    "--automation-level",
                    "adaptive",
                    "--wall-clock-budget-sec",
                    "12.5",
                    "--gpu-hour-budget",
                    "1.5",
                    "--batch-size",
                    "3",
                    "--planning-interval",
                    "2",
                    "--max-failure-rate",
                    "0.25",
                    "--max-repeated-failures",
                    "4",
                    "--max-no-improvement-batches",
                    "5",
                    "--max-workers",
                    "2",
                    "--gate",
                    "held_out_promotion",
                    "--single-gate",
                    "--no-resume",
                ],
            )

        assert result.exit_code == 0
        assert mock_run.called
        assert Path(mock_run.call_args.args[0]) == DISCOVERY_YAML
        assert mock_run.call_args.kwargs["output"] == tmp_path / "run"
        assert mock_run.call_args.kwargs["max_candidates"] == 7
        assert mock_run.call_args.kwargs["gate"] == "held_out_promotion"
        assert mock_run.call_args.kwargs["gate_execution_mode"] == "single_gate"
        assert "cascade" not in mock_run.call_args.kwargs
        assert mock_run.call_args.kwargs["max_workers"] == 2
        assert mock_run.call_args.kwargs["resume"] is False
        assert mock_run.call_args.kwargs["automation_overrides"] == {
            "automation_level": "adaptive",
            "wall_clock_budget_sec": 12.5,
            "gpu_hour_budget": 1.5,
            "batch_size": 3,
            "planning_interval": 2,
            "max_failure_rate": 0.25,
            "max_repeated_failures": 4,
            "max_no_improvement_batches": 5,
        }


# ---------------------------------------------------------------------------
# validate command
# ---------------------------------------------------------------------------


class TestValidateCommand:
    """Validate command tests."""

    def test_validate_valid_config(self) -> None:
        result = runner.invoke(app, ["validate", str(CPU_EXPERIMENT_YAML)])
        assert result.exit_code == 0
        assert "passed" in result.stdout.lower()

    def test_validate_nonexistent_file(self) -> None:
        result = runner.invoke(app, ["validate", "/nonexistent/path.yaml"])
        assert result.exit_code != 0

    def test_validate_invalid_yaml(self, tmp_path: Path) -> None:
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("metadata:\n  name: test\n")
        result = runner.invoke(app, ["validate", str(bad_yaml)])
        assert result.exit_code != 0

    def test_validate_multinode_command_calls_run(self, tmp_path: Path) -> None:
        with patch("inventory_lab.run.run_validate_multinode") as mock_run:
            mock_run.return_value = {
                "experiment_name": "baseline_structure_multinode_smoke",
                "world_size": 1,
            }
            result = runner.invoke(
                app,
                [
                    "validate-multinode",
                    str(EXPERIMENT_YAML),
                    "--output-dir",
                    str(tmp_path),
                ],
            )

        assert result.exit_code == 0
        assert mock_run.called
        assert Path(mock_run.call_args.args[0]) == EXPERIMENT_YAML
        assert mock_run.call_args.kwargs["output_dir"] == tmp_path


# ---------------------------------------------------------------------------
# sweep command
# ---------------------------------------------------------------------------


class TestSweepCommand:
    """Sweep command delegates to Ray Tune."""

    def test_sweep_requires_valid_sweep_yaml(self) -> None:
        # Passing an experiment YAML (not a sweep YAML) should fail gracefully
        result = runner.invoke(app, ["sweep", str(EXPERIMENT_YAML)])
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# run_validate unit test
# ---------------------------------------------------------------------------


class TestRunValidate:
    """run_validate returns a validated ExperimentConfig."""

    def test_returns_experiment_config(self) -> None:
        from inventory_lab.run import run_validate

        config = run_validate(CPU_EXPERIMENT_YAML)
        assert isinstance(config, ExperimentConfig)
        assert config.metadata.name == "eval_trained_policy_smoke"

    def test_raises_on_missing_file(self) -> None:
        from inventory_lab.run import run_validate

        with pytest.raises(FileNotFoundError):
            run_validate(Path("/nonexistent/path.yaml"))


class TestRunValidateMultinode:
    """Unit coverage for multi-node preflight helpers."""

    def test_probe_shared_checkpoint_dir_single_rank(self, tmp_path: Path) -> None:
        from inventory_lab.distributed import DistInfo
        from inventory_lab.run import _probe_shared_checkpoint_dir

        result = _probe_shared_checkpoint_dir(
            tmp_path,
            DistInfo(),
            experiment_name="unit-test",
        )

        assert result["output_dir"] == str(tmp_path)
        assert result["world_size"] == 1
        assert result["rank_results"] == [{"rank": 0, "readable": True, "error": None}]
        assert not list(tmp_path.glob(".inventory_lab_multinode_probe_*.json"))


# ---------------------------------------------------------------------------
# run_baseline smoke test
# ---------------------------------------------------------------------------


class TestRunBaseline:
    """run_baseline produces MonteCarloResult with valid KPIs."""

    @pytest.fixture()
    def small_baseline_result(self, tmp_path: Path):
        """Run a minimal baseline evaluation."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation

        config = load_experiment(CPU_EXPERIMENT_YAML)
        # Override to tiny scale for speed
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = run_monte_carlo_evaluation(config)
        return result

    def test_result_has_episodes(self, small_baseline_result) -> None:
        assert len(small_baseline_result.episode_records) > 0

    def test_result_has_summary(self, small_baseline_result) -> None:
        assert "total_cost" in small_baseline_result.summary

    def test_total_cost_is_finite(self, small_baseline_result) -> None:
        for rec in small_baseline_result.episode_records:
            assert rec["total_cost"] != float("inf")
            assert rec["total_cost"] != float("-inf")

    def test_fill_rate_in_unit_interval(self, small_baseline_result) -> None:
        for rec in small_baseline_result.episode_records:
            if "fill_rate" in rec:
                assert 0.0 <= rec["fill_rate"] <= 1.0


# ---------------------------------------------------------------------------
# baseline CLI smoke test (mocked to avoid full GPU run)
# ---------------------------------------------------------------------------


class TestBaselineCLISmoke:
    """Baseline CLI command invokes run_baseline."""

    def test_baseline_command_calls_run(self) -> None:
        with patch("inventory_lab.run.run_baseline") as mock_run:
            mock_run.return_value = None
            runner.invoke(app, ["baseline", str(EXPERIMENT_YAML)])
            assert mock_run.called
            call_args = mock_run.call_args
            assert Path(call_args[0][0]) == EXPERIMENT_YAML


class TestDiscoverEvaluateCLI:
    """Discovery evaluator CLI option forwarding."""

    def test_single_gate_flag_disables_cascade(self, tmp_path: Path) -> None:
        discovery_yaml = tmp_path / "discovery.yaml"
        discovery_yaml.write_text("name: placeholder\n", encoding="utf-8")
        output = tmp_path / "eval"
        score_path = output / "score.json"
        with patch("inventory_lab.run.run_discover_evaluate") as mock_run:
            mock_run.return_value = SimpleNamespace(
                score=SimpleNamespace(status="passed"),
                score_path=score_path,
            )
            result = runner.invoke(
                app,
                [
                    "discover-evaluate",
                    str(discovery_yaml),
                    "--candidate",
                    "builtin:no_order",
                    "--output",
                    str(output),
                    "--gate",
                    "tiny_invariant_rollout",
                    "--single-gate",
                ],
            )

        assert result.exit_code == 0
        assert mock_run.called
        assert mock_run.call_args.kwargs["gate"] == "tiny_invariant_rollout"
        assert mock_run.call_args.kwargs["gate_execution_mode"] == "single_gate"
        assert "cascade" not in mock_run.call_args.kwargs


class TestDiscoverImplementCandidateCLI:
    """Implementation CLI option forwarding."""

    def test_implement_candidate_forwards_options(self, tmp_path: Path) -> None:
        discovery_yaml = tmp_path / "discovery.yaml"
        discovery_yaml.write_text("name: placeholder\n", encoding="utf-8")
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        score_path = run_dir / "score.json"
        handoff_path = run_dir / "implementation" / "implement_task_001.json"
        with patch("inventory_lab.run.run_discover_implement_candidate") as mock_run:
            mock_run.return_value = SimpleNamespace(
                candidate_harness_result=SimpleNamespace(
                    run_record=SimpleNamespace(status="succeeded")
                ),
                review_result=SimpleNamespace(
                    review_record=SimpleNamespace(review_status="accepted")
                ),
                evaluation_result=SimpleNamespace(
                    score=SimpleNamespace(status="passed"),
                    score_path=score_path,
                ),
                handoff_path=handoff_path,
            )
            result = runner.invoke(
                app,
                [
                    "discover-implement-candidate",
                    str(discovery_yaml),
                    "--run-dir",
                    str(run_dir),
                    "--task-packet",
                    "task_001",
                    "--gate",
                    "tiny_invariant_rollout",
                    "--single-gate",
                ],
            )

        assert result.exit_code == 0
        assert mock_run.called
        assert mock_run.call_args.kwargs["run_dir"] == run_dir
        assert mock_run.call_args.kwargs["task_packet"] == "task_001"
        assert mock_run.call_args.kwargs["gate"] == "tiny_invariant_rollout"
        assert mock_run.call_args.kwargs["gate_execution_mode"] == "single_gate"
        assert "cascade" not in mock_run.call_args.kwargs


# ---------------------------------------------------------------------------
# train --resume-from CLI tests
# ---------------------------------------------------------------------------


class TestTrainResumeCLI:
    """Train --resume-from option is accepted and resolved."""

    def test_train_help_shows_resume_from(self) -> None:
        result = runner.invoke(app, ["train", "--help"])
        assert result.exit_code == 0
        assert "resume-from" in result.stdout.lower()

    def test_resume_from_passed_to_run_train(self, tmp_path: Path) -> None:
        """--resume-from value is forwarded to run_train."""
        # Create a fake checkpoint file so typer doesn't reject it
        fake_ckpt = tmp_path / "checkpoint_000010.pt"
        fake_ckpt.touch()

        with patch("inventory_lab.run.run_train") as mock_run:
            mock_run.return_value = None
            runner.invoke(
                app,
                ["train", str(EXPERIMENT_YAML), "--resume-from", str(fake_ckpt)],
            )
            assert mock_run.called
            call_kwargs = mock_run.call_args
            assert call_kwargs.kwargs.get("resume_from") == fake_ckpt

    def test_resolve_checkpoint_from_directory(self, tmp_path: Path) -> None:
        """_resolve_checkpoint_path picks the latest checkpoint from a dir."""
        from inventory_lab.run import _resolve_checkpoint_path

        (tmp_path / "checkpoint_000010.pt").touch()
        (tmp_path / "checkpoint_000020.pt").touch()
        (tmp_path / "checkpoint_000005.pt").touch()

        result = _resolve_checkpoint_path(tmp_path)
        assert result == tmp_path / "checkpoint_000020.pt"

    def test_resolve_checkpoint_from_file(self, tmp_path: Path) -> None:
        """_resolve_checkpoint_path returns the file directly."""
        from inventory_lab.run import _resolve_checkpoint_path

        ckpt = tmp_path / "checkpoint_000010.pt"
        ckpt.touch()
        assert _resolve_checkpoint_path(ckpt) == ckpt

    def test_resolve_checkpoint_empty_dir_raises(self, tmp_path: Path) -> None:
        """_resolve_checkpoint_path raises when directory has no checkpoints."""
        from inventory_lab.run import _resolve_checkpoint_path

        with pytest.raises(FileNotFoundError, match="No checkpoint"):
            _resolve_checkpoint_path(tmp_path)

    def test_resolve_nonexistent_path_raises(self) -> None:
        """_resolve_checkpoint_path raises for nonexistent paths."""
        from inventory_lab.run import _resolve_checkpoint_path

        with pytest.raises(FileNotFoundError, match="does not exist"):
            _resolve_checkpoint_path(Path("/nonexistent/path"))
