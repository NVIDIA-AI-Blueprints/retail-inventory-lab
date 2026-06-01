"""Regression tests for the offline discovery contract preflight."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from inventory_lab.discovery import contract_check, deep_agents_runner
from inventory_lab.discovery.candidate_workspace_contract import (
    CANDIDATE_MODULE_PATH,
    candidate_artifact_output_dir,
    candidate_workspace_required_outputs,
)
from inventory_lab.discovery.constants import (
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    TS2_PASS_THROUGH_GATE_NAME,
)
from inventory_lab.discovery.contract_check import (
    report_exit_code,
    report_to_human,
    report_to_json,
    run_discovery_contract_check,
)
from inventory_lab.discovery.deep_agents_runner import (
    DeepAgentsWorkflowExecutionError,
    DeepAgentsWorkflowExecutor,
)
from inventory_lab.discovery.models import contract_diagnostic
from inventory_lab.discovery.prompts import stable_hash
from inventory_lab.run import run_discover_plan_candidates
from tests.regression.test_discovery_deep_agents_config import _PlanningFixtureExecutor
from tests.regression.test_discovery_task_packets import (
    _discovery_config,
    _write_baseline_pack,
    _write_ideas_and_selector,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DISCOVERY_CONFIG = REPO_ROOT / "configs" / "discovery" / "baseline.yaml"
README = REPO_ROOT / "README.md"
CLI = REPO_ROOT / "src" / "inventory_lab" / "cli.py"


def test_clean_repository_contract_passes_without_artifacts(tmp_path: Path) -> None:
    planned_run_dir = tmp_path / "planned_run"

    report = run_discovery_contract_check(DISCOVERY_CONFIG)

    assert report.status == "passed"
    assert report.next_action == "continue"
    assert report.summary.diagnostic_count == 0
    assert report.diagnostics == []
    assert report.redaction.hidden_seed_ids_absent is True
    assert report.redaction.hidden_stress_details_absent is True
    assert report.redaction.credentials_absent is True
    assert report_exit_code(report) == 0
    assert not planned_run_dir.exists()


def test_contract_check_human_output_stays_static_for_targeted_validation() -> None:
    report = run_discovery_contract_check(DISCOVERY_CONFIG)
    human = report_to_human(report)
    payload = report_to_json(report)

    assert report.status == "passed"
    assert "discover-contract-check: passed" in human
    assert "Next action: continue" in human
    assert "Diagnostics: 0 errors, 0 warnings, 0 info" in human
    assert "999991" not in payload
    assert "999992" not in payload
    assert "inf_key" not in payload


def test_readme_preflight_runs_before_candidate_and_evaluator_work() -> None:
    commands = _logical_readme_commands(README.read_text(encoding="utf-8"))
    assert any("uv run inventory-lab discover-workflow-once" in command for command in commands)
    assert any("uv run inventory-lab discover-until-winner" in command for command in commands)
    readme = README.read_text(encoding="utf-8")
    assert "artifacts/discovery/contract_checks/ts1_contract_preflight.json" in readme
    assert "before any candidate generation or evaluator work" in readme


def test_json_report_has_stable_repair_fields_for_config_drift(tmp_path: Path) -> None:
    config_path = _mutated_config(
        tmp_path,
        lambda raw: raw["workflow"].update({"target_nn_candidates": 0}),
    )

    payload = json.loads(report_to_json(run_discovery_contract_check(config_path)))

    assert payload["status"] == "failed"
    assert payload["next_action"] == "delegate_repair"
    diagnostic = _diagnostic(payload, "CONFIG_WORKFLOW_TARGET_DRIFT")
    assert diagnostic["severity"] == "error"
    assert diagnostic["classification_impact"] == "none"
    assert diagnostic["repair_action"] == "delegate_repair"
    assert diagnostic["missing_or_invalid_field"] == "workflow.target_nn_candidates"
    assert diagnostic["producer"]
    assert diagnostic["consumer"]
    assert diagnostic["owner"]
    assert diagnostic["owning_contract"]
    assert diagnostic["path_or_command"]
    assert diagnostic["redacted_remediation_hint"]
    human = report_to_human(run_discovery_contract_check(config_path))
    assert "field=workflow.target_nn_candidates" in human
    assert "repair_action=delegate_repair" in human
    assert "producer=" in human
    assert "consumer=" in human
    assert "owner=" in human


def test_unclassified_hard_diagnostics_delegate_repair_by_default() -> None:
    diagnostic = contract_diagnostic(
        code="SOURCE_SHAPE_DRIFT",
        severity="error",
        classification_impact="none",
        repair_action=None,
        missing_or_invalid_field="source_shape",
        producer="producer.py",
        consumer="consumer.py",
        owner="Source shape",
        owning_contract="source contract",
        path_or_command="producer.py",
        redacted_remediation_hint="Repair the source shape.",
    )

    assert diagnostic.repair_action == "delegate_repair"


def test_contract_check_accepts_omitted_workflow_target_default(tmp_path: Path) -> None:
    config_path = _mutated_config(
        tmp_path,
        lambda raw: raw.pop("workflow"),
    )

    report = run_discovery_contract_check(config_path)

    assert report.status == "passed"
    assert "CONFIG_WORKFLOW_TARGET_DRIFT" not in _codes(report)


def test_contract_check_redacts_credential_like_diagnostic_payload(tmp_path: Path) -> None:
    credential_like_run_dir = tmp_path / "nvapi-secret-token-1234567890"

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=credential_like_run_dir)
    payload = report_to_json(report)

    assert report.redaction.credentials_absent is True
    assert "nvapi-secret-token-1234567890" not in payload
    assert "[REDACTED_CREDENTIAL]" in payload


def test_contract_check_reports_shared_constant_owners() -> None:
    report = run_discovery_contract_check(DISCOVERY_CONFIG)

    assert report.status == "passed"
    assert candidate_workspace_required_outputs()["candidate_module"] == CANDIDATE_MODULE_PATH
    assert contract_check.candidate_workspace_required_outputs() == (
        candidate_workspace_required_outputs()
    )
    raw = yaml.safe_load(DISCOVERY_CONFIG.read_text(encoding="utf-8"))
    assert any(gate["name"] == TS2_PASS_THROUGH_GATE_NAME for gate in raw["gates"])


def test_missing_deep_agents_foundation_config_produces_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        contract_check,
        "_DEEP_AGENTS_EXPECTED_CONFIG_PATHS",
        (Path("configs/discovery/deep_agents/missing.yaml"),),
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG)

    assert "DEEP_AGENTS_CONFIG_MISSING" in _codes(report)
    assert report_exit_code(report) == 1


def test_malformed_deep_agents_trace_produces_diagnostic(tmp_path: Path) -> None:
    trace_dir = tmp_path / "deep_agents" / "traces"
    trace_dir.mkdir(parents=True)
    (trace_dir / "bad.jsonl").write_text("{}\n", encoding="utf-8")

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=tmp_path)

    assert "DEEP_AGENTS_TRACE_MALFORMED" in _codes(report)
    assert report_exit_code(report) == 1


def test_missing_deep_agents_runtime_package_classifies_blocked_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        contract_check,
        "_missing_deep_agents_runtime_packages",
        lambda: ["deepagents"],
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG)

    diagnostic = next(
        item for item in report.diagnostics if item.code == "DEEP_AGENTS_RUNTIME_MISSING"
    )
    assert diagnostic.classification_impact == "blocked_environment"
    assert diagnostic.repair_action == "blocked_environment"
    assert diagnostic.missing_or_invalid_field == "python_packages"
    assert report.next_action == "blocked_environment"
    assert report_exit_code(report) == 1


def test_missing_deep_agents_model_credentials_classifies_blocked_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _missing_credential(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("required model credential environment variable is unset: inf_key")

    monkeypatch.setattr(deep_agents_runner, "build_deep_agent_graph", _missing_credential)
    evidence_path = tmp_path / "analysis_evidence" / "analysis_evidence_pack.json"
    evidence_path.parent.mkdir(parents=True)
    evidence_path.write_text('{"analysis_evidence_pack_id": "pack"}\n', encoding="utf-8")

    with pytest.raises(DeepAgentsWorkflowExecutionError) as exc_info:
        DeepAgentsWorkflowExecutor().run(
            REPO_ROOT / "configs" / "discovery" / "deep_agents" / "analyze.yaml",
            run_dir=tmp_path,
            input_artifact_ids=["analysis_evidence/analysis_evidence_pack.json"],
            output_artifact_ids=["analysis_report", "agent_trace"],
            proposed_command_or_task="discover-analyze",
            hidden_seed_ids=[999_991],
        )

    assert exc_info.value.classification_impact == "blocked_environment"
    assert exc_info.value.category == "model_credentials"


def test_planning_artifact_context_hash_missing_produces_diagnostic(tmp_path: Path) -> None:
    run_dir, task_packet_path = _deep_agents_planning_run(tmp_path)
    payload = json.loads(task_packet_path.read_text(encoding="utf-8"))
    payload["context_pack_ref"] = {}
    payload["input_artifact_hashes"].pop("context/context_pack.json", None)
    task_packet_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)

    assert "TASK_PACKET_CONTEXT_PACK_HASH_MISSING" in _codes(report)
    assert report_exit_code(report) == 1


def test_planning_artifact_hash_drift_produces_diagnostic(tmp_path: Path) -> None:
    run_dir, task_packet_path = _deep_agents_planning_run(tmp_path)
    payload = json.loads(task_packet_path.read_text(encoding="utf-8"))
    payload["prompt_hash"] = "0" * 64
    task_packet_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)

    assert "TASK_PACKET_HASH_DRIFT" in _codes(report)
    assert "PROMPT_TASK_PACKET_HASH_DRIFT" in _codes(report)
    assert report.next_action == "clean_regenerate"
    assert {
        item.repair_action
        for item in report.diagnostics
        if item.code in {"TASK_PACKET_HASH_DRIFT", "PROMPT_TASK_PACKET_HASH_DRIFT"}
    } == {"clean_regenerate"}
    assert report_exit_code(report) == 1


def test_planning_artifact_stale_runtime_budget_produces_diagnostic(
    tmp_path: Path,
) -> None:
    run_dir, task_packet_path = _deep_agents_planning_run(tmp_path)
    payload = json.loads(task_packet_path.read_text(encoding="utf-8"))
    payload["evaluation_plan"]["runtime_hot_path_contract"].pop("act_timing_repeats")
    task_packet_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)

    diagnostic = next(
        item
        for item in report.diagnostics
        if item.code == "TASK_PACKET_RUNTIME_HOT_PATH_FIELD_MISSING"
    )
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert report_exit_code(report) == 1


def test_task_packet_simulator_semantic_mutation_fails_closed(tmp_path: Path) -> None:
    run_dir, task_packet_path = _deep_agents_planning_run(tmp_path)
    payload = json.loads(task_packet_path.read_text(encoding="utf-8"))
    payload["allowed_mutation_surface_contract"][0]["mdp_semantic_change"] = True
    task_packet_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)

    diagnostic = next(
        item
        for item in report.diagnostics
        if item.code == "TASK_PACKET_SIMULATOR_SEMANTIC_MUTATION"
    )
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.repair_action == "manual_review"
    assert report.next_action == "manual_review"
    assert report_exit_code(report) == 1


def test_planning_artifact_redaction_failures_produce_diagnostics(tmp_path: Path) -> None:
    run_dir, task_packet_path = _deep_agents_planning_run(tmp_path)
    prompt_id = json.loads(task_packet_path.read_text(encoding="utf-8"))["prompt_id"]
    prompt_path = run_dir / "prompts" / f"{prompt_id}.md"
    prompt_path.write_text(
        prompt_path.read_text(encoding="utf-8")
        + "\nDo not expose context/context_pack.json or .cursor/skills/run; seed 2101.\n",
        encoding="utf-8",
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)

    seed_diagnostic = next(
        item for item in report.diagnostics if item.code == "PLANNING_ARTIFACT_HIDDEN_SEED_LEAK"
    )
    prompt_diagnostic = next(
        item
        for item in report.diagnostics
        if item.code == "PLANNING_ARTIFACT_CANDIDATE_PROMPT_MARKER_EXPOSURE"
    )
    invisible_path_diagnostic = next(
        item
        for item in report.diagnostics
        if item.code == "PLANNING_ARTIFACT_CANDIDATE_INVISIBLE_PATH_EXPOSURE"
    )
    assert seed_diagnostic.classification_impact == "blocked_artifact_contract"
    assert prompt_diagnostic.classification_impact == "blocked_artifact_contract"
    assert invisible_path_diagnostic.classification_impact == "blocked_artifact_contract"
    assert report_exit_code(report) == 1


def test_maintainer_metadata_marker_drift_is_precisely_routed(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    metadata_path = run_dir / "prompts" / "prompt_metadata.json"
    metadata_path.parent.mkdir(parents=True)
    markdown = "# Candidate prompt\n"
    prompt_hash = stable_hash({"markdown": markdown.rstrip("\n")})
    (run_dir / "prompts" / "prompt_metadata.md").write_text(markdown, encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "prompt_id": "prompt_metadata",
                "prompt_hash": prompt_hash,
                "context_pack_ref": {"context_pack_hash": "metadata-only"},
                "maintainer_note": "See docs/internal.md",
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)

    diagnostic = next(
        item
        for item in report.diagnostics
        if item.code == "PLANNING_ARTIFACT_MAINTAINER_METADATA_MARKER_DRIFT"
    )
    assert diagnostic.severity == "error"
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.repair_action == "delegate_repair"
    assert diagnostic.owner == "Maintainer-only planning metadata"
    assert report.status == "failed"
    assert report_exit_code(report) == 1


def test_planning_artifact_credentials_fail_closed_on_metadata_surface(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    metadata_path = run_dir / "prompts" / "prompt_metadata.json"
    metadata_path.parent.mkdir(parents=True)
    markdown = "# Candidate prompt\n"
    prompt_hash = stable_hash({"markdown": markdown.rstrip("\n")})
    (run_dir / "prompts" / "prompt_metadata.md").write_text(markdown, encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "prompt_id": "prompt_metadata",
                "prompt_hash": prompt_hash,
                "context_pack_ref": {"context_pack_hash": "metadata-only"},
                "bad_secret": "nvapi-this-must-not-enter-artifacts",
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)
    payload = report_to_json(report)

    diagnostic = next(
        item for item in report.diagnostics if item.code == "PLANNING_ARTIFACT_CREDENTIAL_LEAK"
    )
    assert diagnostic.severity == "error"
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.repair_action == "manual_review"
    assert "nvapi-this-must-not-enter-artifacts" not in payload
    assert report.redaction.credentials_absent is True
    assert report_exit_code(report) == 1


def test_planning_artifact_hidden_stress_details_fail_closed_on_context_surface(
    tmp_path: Path,
) -> None:
    run_dir, _task_packet_path = _deep_agents_planning_run(tmp_path)
    context_path = run_dir / "context" / "context_pack.json"
    context = json.loads(context_path.read_text(encoding="utf-8"))
    context["unsafe_hidden_stress_path"] = "configs/discovery/seeds/hidden_stress_case.yaml"
    context_path.write_text(json.dumps(context, sort_keys=True, indent=2) + "\n")

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)

    diagnostic = next(
        item for item in report.diagnostics if item.code == "PLANNING_ARTIFACT_HIDDEN_STRESS_LEAK"
    )
    assert diagnostic.severity == "error"
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.repair_action == "clean_regenerate"
    assert diagnostic.owner == "Agent-visible planning context artifacts"
    assert report_exit_code(report) == 1


def test_missing_optional_run_dir_warns_and_exits_zero(tmp_path: Path) -> None:
    missing_run_dir = tmp_path / "not_created"

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=missing_run_dir)

    assert report.status == "passed"
    assert report.next_action == "continue"
    assert report.summary.warning_count == 1
    assert _codes(report) == {"RUN_DIR_NOT_PRESENT"}
    assert report.diagnostics[0].repair_action == "continue"
    assert report_exit_code(report) == 0
    assert not missing_run_dir.exists()


def test_run_dir_file_routes_to_manual_review(tmp_path: Path) -> None:
    run_dir_file = tmp_path / "not_a_directory"
    run_dir_file.write_text("not a run directory\n", encoding="utf-8")

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir_file)

    diagnostic = next(item for item in report.diagnostics if item.code == "RUN_DIR_NOT_DIRECTORY")
    assert diagnostic.classification_impact == "none"
    assert diagnostic.repair_action == "manual_review"
    assert report.next_action == "manual_review"
    assert report_exit_code(report) == 1


def test_readme_shell_shape_drift_produces_diagnostic(tmp_path: Path) -> None:
    readme_path = tmp_path / "README.md"
    readme_path.write_text(
        README.read_text(encoding="utf-8").replace(
            "uv run inventory-lab discover-workflow-once",
            "uv run inventory-lab discover-workflow-once | cat",
            1,
        ),
        encoding="utf-8",
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG, readme_path=readme_path)

    diagnostic = next(
        item for item in report.diagnostics if item.code == "README_WORKFLOW_SHELL_SHAPE_DRIFT"
    )
    assert diagnostic.classification_impact == "none"
    assert diagnostic.repair_action == "delegate_repair"
    assert report.next_action == "delegate_repair"
    assert report_exit_code(report) == 1


def test_config_target_drift_produces_diagnostic(tmp_path: Path) -> None:
    config_path = _mutated_config(
        tmp_path,
        lambda raw: raw["target"].update({"scenario": "baseline_structure"}),
    )

    report = run_discovery_contract_check(config_path)

    diagnostic = next(
        item for item in report.diagnostics if item.code == "CONFIG_TARGET_SCENARIO_DRIFT"
    )
    assert diagnostic.classification_impact == "none"
    assert diagnostic.repair_action == "delegate_repair"
    assert report.next_action == "delegate_repair"
    assert report_exit_code(report) == 1


def test_candidate_workspace_expected_output_drift_produces_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = contract_check.task_packet_expected_outputs

    def drifted_expected_outputs(task_packet_id: str) -> dict[str, object]:
        expected = dict(original(task_packet_id))
        expected["candidate_file"] = (
            f"{candidate_artifact_output_dir(task_packet_id)}/{CANDIDATE_MODULE_PATH}"
        )
        return expected

    monkeypatch.setattr(contract_check, "task_packet_expected_outputs", drifted_expected_outputs)

    report = run_discovery_contract_check(DISCOVERY_CONFIG)

    diagnostic = next(
        item for item in report.diagnostics if item.code == "TASK_PACKET_CANDIDATE_OUTPUT_DRIFT"
    )
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.repair_action == "delegate_repair"
    assert report_exit_code(report) == 1


def test_runtime_hot_path_budget_field_missing_produces_diagnostic(tmp_path: Path) -> None:
    def mutate(raw: dict) -> None:
        for gate in raw["gates"]:
            if gate["name"] == "runtime_gpu_hot_path":
                gate["budget"].pop("max_act_time_ratio")

    config_path = _mutated_config(tmp_path, mutate)

    report = run_discovery_contract_check(config_path)

    budget_diagnostic = next(
        item
        for item in report.diagnostics
        if item.code == "RUNTIME_HOT_PATH_BUDGET_FIELD_MISSING"
    )
    contract_diagnostic_item = next(
        item
        for item in report.diagnostics
        if item.code == "RUNTIME_HOT_PATH_CONTRACT_INVALID"
    )
    assert budget_diagnostic.classification_impact == "blocked_artifact_contract"
    assert contract_diagnostic_item.classification_impact == "blocked_artifact_contract"
    assert report_exit_code(report) == 1


def test_runtime_hot_path_contract_surface_drift_produces_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = contract_check.prompt_evaluation_plan

    def drifted_evaluation_plan(config) -> dict:
        plan = original(config)
        plan["runtime_hot_path_contract"] = {
            **plan["runtime_hot_path_contract"],
            "act_timing_repeats": 99,
        }
        return plan

    monkeypatch.setattr(contract_check, "prompt_evaluation_plan", drifted_evaluation_plan)

    report = run_discovery_contract_check(DISCOVERY_CONFIG)

    assert "RUNTIME_HOT_PATH_CONTRACT_SURFACE_DRIFT" in _codes(report)
    assert report_exit_code(report) == 1


def test_ts1_neural_contract_surface_drift_produces_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = contract_check.candidate_api_contract

    def drifted_candidate_api_contract(config) -> dict:
        api = original(config)
        api.pop(TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD, None)
        return api

    monkeypatch.setattr(contract_check, "candidate_api_contract", drifted_candidate_api_contract)

    report = run_discovery_contract_check(DISCOVERY_CONFIG)

    assert "TS1_NEURAL_IMPLEMENTATION_CONTRACT_MISSING" in _codes(report)
    assert report_exit_code(report) == 1


def test_prompt_token_source_drift_produces_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        contract_check,
        "missing_candidate_workspace_prompt_contract_tokens",
        lambda _markdown, **_kwargs: [CANDIDATE_MODULE_PATH],
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG)

    assert "PROMPT_REQUIRED_TOKEN_DRIFT" in _codes(report)
    assert report_exit_code(report) == 1


def test_ts2_gate_wiring_drift_produces_diagnostic(tmp_path: Path) -> None:
    def mutate(raw: dict) -> None:
        for gate in raw["gates"]:
            if gate["name"] == TS2_PASS_THROUGH_GATE_NAME:
                gate["kind"] = "ts1_search_ranking"

    config_path = _mutated_config(tmp_path, mutate)

    report = run_discovery_contract_check(config_path)

    diagnostic = next(item for item in report.diagnostics if item.code == "TS2_GATE_WIRING_DRIFT")
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert report_exit_code(report) == 1


def test_final_report_command_drift_produces_diagnostic(tmp_path: Path) -> None:
    cli_path = tmp_path / "cli.py"
    cli_path.write_text(
        CLI.read_text(encoding="utf-8").replace(
            '@app.command("discover-final-report")',
            '@app.command("discover-final-report-drift")',
            1,
        ),
        encoding="utf-8",
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG, cli_path=cli_path)

    diagnostic = next(
        item
        for item in report.diagnostics
        if item.code == "CLI_DISCOVERY_COMMAND_MISSING"
        and item.missing_or_invalid_field == "discover-final-report"
    )
    assert diagnostic.classification_impact == "none"
    assert diagnostic.repair_action == "delegate_repair"
    assert diagnostic.producer == "src/inventory_lab/cli.py Typer app"
    assert diagnostic.consumer == "README workflow and repair automation"
    assert report.next_action == "delegate_repair"
    assert report_exit_code(report) == 1


def test_cli_command_probe_ignores_harmless_decorator_formatting(tmp_path: Path) -> None:
    cli_path = tmp_path / "cli.py"
    cli_path.write_text(
        CLI.read_text(encoding="utf-8").replace(
            '@app.command("discover-final-report")',
            '@app.command(\n    "discover-final-report"\n)',
            1,
        ),
        encoding="utf-8",
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG, cli_path=cli_path)

    assert "CLI_DISCOVERY_COMMAND_MISSING" not in _codes(report)
    assert report.status == "passed"
    assert report_exit_code(report) == 0


def _mutated_config(tmp_path: Path, mutate: Callable[[dict], None]) -> Path:
    raw = yaml.safe_load(DISCOVERY_CONFIG.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    mutate(raw)
    path = tmp_path / "discovery.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_contract_repair_action_default_has_single_owner() -> None:
    definitions = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "src").rglob("*.py")
        if "def _default_repair_action(" in path.read_text(encoding="utf-8")
    ]

    assert definitions == ["src/inventory_lab/discovery/models.py"]


def _deep_agents_planning_run(tmp_path: Path) -> tuple[Path, Path]:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_agents_contract_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)
    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id for idea in ideas],
        idea_budget=2,
        candidate_budget=1,
        combine=True,
        baseline_pack=baseline_path,
        agent_executor=_PlanningFixtureExecutor(),
    )
    assert result.task_packet_bundle is not None
    return run_dir, result.task_packet_bundle.task_packet_path


def _codes(report: object) -> set[str]:
    return {item.code for item in report.diagnostics}


def _diagnostic(payload: dict, code: str) -> dict:
    return next(item for item in payload["diagnostics"] if item["code"] == code)


def _logical_readme_commands(readme: str) -> list[str]:
    section = readme.split("### Runnable discovery workflow", maxsplit=1)[1]
    section = section.split("### Trainable checkpoint tier", maxsplit=1)[0]
    block_start = section.index("```bash") + len("```bash")
    block_end = section.index("```", block_start)
    block = section[block_start:block_end].strip()
    commands: list[str] = []
    current: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            current.append(stripped[:-1].strip())
            continue
        current.append(stripped)
        commands.append(" ".join(current))
        current = []
    assert not current
    return commands
