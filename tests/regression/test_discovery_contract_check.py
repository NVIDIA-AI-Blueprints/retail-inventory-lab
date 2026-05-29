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
    assert "Diagnostics: 0 errors, 0 warnings, 0 info" in human
    assert "does not invoke NAT/OpenCode" not in human
    assert "999991" not in payload
    assert "999992" not in payload
    assert "inf_key" not in payload


def test_readme_preflight_runs_before_candidate_and_evaluator_work() -> None:
    commands = _logical_readme_commands(README.read_text(encoding="utf-8"))
    preflight_index = next(
        index
        for index, command in enumerate(commands)
        if "uv run inventory-lab discover-contract-check" in command
    )
    assert (
        "artifacts/discovery/contract_checks/ts1_contract_preflight.json"
        in commands[preflight_index]
    )

    for token in (
        "uv run inventory-lab discover-review",
        "uv run inventory-lab discover-evaluate",
        "uv run inventory-lab discover-baseline",
        "uv run inventory-lab discover-run",
        "uv run inventory-lab discover-ts2-pass-through",
        "uv run inventory-lab discover-final-report",
    ):
        command_index = next(index for index, command in enumerate(commands) if token in command)
        assert preflight_index < command_index


def test_json_report_has_stable_repair_fields_for_config_drift(tmp_path: Path) -> None:
    config_path = _mutated_config(
        tmp_path,
        lambda raw: raw["workflow"].update({"target_nn_candidates": 9}),
    )

    payload = json.loads(report_to_json(run_discovery_contract_check(config_path)))

    assert payload["status"] == "failed"
    diagnostic = _diagnostic(payload, "CONFIG_WORKFLOW_TARGET_DRIFT")
    assert diagnostic["severity"] == "error"
    assert diagnostic["classification_impact"] == "blocked_artifact_contract"
    assert diagnostic["missing_or_invalid_field"] == "workflow.target_nn_candidates"
    assert diagnostic["producer"]
    assert diagnostic["consumer"]
    assert diagnostic["owner"]
    assert diagnostic["owning_contract"]
    assert diagnostic["path_or_command"]
    assert diagnostic["redacted_remediation_hint"]
    human = report_to_human(run_discovery_contract_check(config_path))
    assert "field=workflow.target_nn_candidates" in human
    assert "producer=" in human
    assert "consumer=" in human
    assert "owner=" in human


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
    assert diagnostic.missing_or_invalid_field == "python_packages"
    assert report_exit_code(report) == 1


def test_missing_deep_agents_model_credentials_classifies_blocked_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _missing_credential(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("required model credential environment variable is unset: inf_key")

    monkeypatch.setattr(deep_agents_runner, "build_deep_agent_graph", _missing_credential)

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


def test_historical_legacy_nat_trace_reader_is_explicit_boundary(tmp_path: Path) -> None:
    from inventory_lab.discovery.legacy_agent_artifacts import read_legacy_nat_trace_records

    trace_path = tmp_path / "nat_trace.jsonl"
    trace_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "trace_id": "nat_trace_task_001",
                "agent_role": "implementation_planner",
                "model_profile": "openai/openai/gpt-5.5",
                "endpoint_class": "nat",
                "workflow_config_path": "configs/discovery/nat/implement_candidate.yaml",
                "function_name": "prepare_opencode_job_manifest",
                "input_artifact_ids": ["task_packets/task_001.json"],
                "output_artifact_ids": ["opencode/jobs/opencode_job_task_001.json"],
                "proposed_command_or_task": "discover-implement-candidate",
                "permissions": ["read_artifacts", "write_opencode_manifests"],
                "status": "succeeded",
                "timestamp": "2026-05-20T00:00:00+00:00",
                "prompt_hash": "prompt-hash",
                "response_hash": "response-hash",
                "redaction_status": "passed",
                "telemetry": {"tokens": 128},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    records = read_legacy_nat_trace_records(trace_path)

    assert len(records) == 1
    assert records[0].trace_id == "nat_trace_task_001"
    assert records[0].function_name == "prepare_opencode_job_manifest"
    assert records[0].status == "succeeded"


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
    assert report_exit_code(report) == 1


def test_planning_artifact_stale_runtime_budget_produces_diagnostic(
    tmp_path: Path,
) -> None:
    run_dir, task_packet_path = _deep_agents_planning_run(tmp_path)
    payload = json.loads(task_packet_path.read_text(encoding="utf-8"))
    payload["evaluation_plan"]["runtime_hot_path_contract"].pop("act_timing_repeats")
    task_packet_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=run_dir)

    assert "TASK_PACKET_RUNTIME_HOT_PATH_FIELD_MISSING" in _codes(report)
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

    assert "PLANNING_ARTIFACT_HIDDEN_SEED_LEAK" in _codes(report)
    assert "PLANNING_ARTIFACT_FORBIDDEN_MARKER_EXPOSURE" in _codes(report)
    assert "PLANNING_ARTIFACT_CANDIDATE_INVISIBLE_PATH_EXPOSURE" in _codes(report)
    assert report_exit_code(report) == 1


def test_missing_optional_run_dir_warns_and_exits_zero(tmp_path: Path) -> None:
    missing_run_dir = tmp_path / "not_created"

    report = run_discovery_contract_check(DISCOVERY_CONFIG, run_dir=missing_run_dir)

    assert report.status == "passed"
    assert report.summary.warning_count == 1
    assert _codes(report) == {"RUN_DIR_NOT_PRESENT"}
    assert report_exit_code(report) == 0
    assert not missing_run_dir.exists()


def test_readme_shell_shape_drift_produces_diagnostic(tmp_path: Path) -> None:
    readme_path = tmp_path / "README.md"
    readme_path.write_text(
        README.read_text(encoding="utf-8").replace(
            "uv run python scripts/check_discovery_docs.py",
            "uv run python scripts/check_discovery_docs.py | cat",
            1,
        ),
        encoding="utf-8",
    )

    report = run_discovery_contract_check(DISCOVERY_CONFIG, readme_path=readme_path)

    assert "README_WORKFLOW_SHELL_SHAPE_DRIFT" in _codes(report)
    assert report_exit_code(report) == 1


def test_config_target_drift_produces_diagnostic(tmp_path: Path) -> None:
    config_path = _mutated_config(
        tmp_path,
        lambda raw: raw["target"].update({"scenario": "baseline_structure"}),
    )

    report = run_discovery_contract_check(config_path)

    assert "CONFIG_TARGET_SCENARIO_DRIFT" in _codes(report)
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

    assert "TASK_PACKET_CANDIDATE_OUTPUT_DRIFT" in _codes(report)
    assert report_exit_code(report) == 1


def test_runtime_hot_path_budget_field_missing_produces_diagnostic(tmp_path: Path) -> None:
    def mutate(raw: dict) -> None:
        for gate in raw["gates"]:
            if gate["name"] == "runtime_gpu_hot_path":
                gate["budget"].pop("max_act_time_ratio")

    config_path = _mutated_config(tmp_path, mutate)

    report = run_discovery_contract_check(config_path)

    assert "RUNTIME_HOT_PATH_BUDGET_FIELD_MISSING" in _codes(report)
    assert "RUNTIME_HOT_PATH_CONTRACT_INVALID" in _codes(report)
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

    assert "TS2_GATE_WIRING_DRIFT" in _codes(report)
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
    assert diagnostic.producer == "src/inventory_lab/cli.py"
    assert diagnostic.consumer == "README workflow and repair automation"
    assert report_exit_code(report) == 1


def _mutated_config(tmp_path: Path, mutate: Callable[[dict], None]) -> Path:
    raw = yaml.safe_load(DISCOVERY_CONFIG.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    mutate(raw)
    path = tmp_path / "discovery.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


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
