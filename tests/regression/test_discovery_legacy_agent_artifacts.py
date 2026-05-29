"""Regression tests for historical NAT/OpenCode artifact readers."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_legacy_agent_artifacts_not_imported_by_production_command_modules() -> None:
    sys.modules.pop("inventory_lab.discovery.legacy_agent_artifacts", None)

    for module_name in (
        "inventory_lab.discovery.contract_check",
        "inventory_lab.discovery.implementation",
        "inventory_lab.discovery.runner",
        "inventory_lab.discovery.evaluator",
        "inventory_lab.discovery.opencode_harness",
    ):
        importlib.import_module(module_name)

    assert "inventory_lab.discovery.legacy_agent_artifacts" not in sys.modules
    for relative in (
        "src/inventory_lab/discovery/contract_check.py",
        "src/inventory_lab/discovery/implementation.py",
        "src/inventory_lab/discovery/runner.py",
        "src/inventory_lab/discovery/evaluator.py",
        "src/inventory_lab/discovery/opencode_harness.py",
    ):
        assert "legacy_agent_artifacts" not in (REPO_ROOT / relative).read_text(encoding="utf-8")


def test_historical_nat_trace_jsonl_fixture_parses(tmp_path: Path) -> None:
    from inventory_lab.discovery.legacy_agent_artifacts import read_legacy_nat_trace_records

    trace_path = tmp_path / "nat_trace.jsonl"
    trace_path.write_text(json.dumps(_legacy_nat_trace_record()) + "\n", encoding="utf-8")

    records = read_legacy_nat_trace_records(trace_path)

    assert len(records) == 1
    assert records[0].trace_id == "nat_trace_task_001"
    assert records[0].function_name == "prepare_opencode_job_manifest"
    assert records[0].status == "succeeded"


def test_historical_opencode_run_record_fixture_parses(tmp_path: Path) -> None:
    from inventory_lab.discovery.legacy_agent_artifacts import read_legacy_opencode_run_record

    run_record_path = tmp_path / "opencode_run_record.json"
    run_record_path.write_text(
        json.dumps(_legacy_opencode_run_record(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    record = read_legacy_opencode_run_record(run_record_path)

    assert record.run_record_id == "opencode_job_task_001_run"
    assert record.status == "succeeded"
    assert record.output_summary is not None
    assert record.output_summary.candidate_module_path == "candidate.py"


def test_historical_opencode_provenance_aliases_parse(tmp_path: Path) -> None:
    from inventory_lab.discovery.legacy_agent_artifacts import (
        normalize_legacy_candidate_implementation_provenance,
        read_legacy_candidate_implementation_provenance,
    )

    provenance_path = tmp_path / "legacy_provenance.json"
    legacy_payload = {
        "task_packet_hash": "task-hash",
        "prompt_hash": "prompt-hash",
        "source_diff_hash": "source-diff-hash",
        "output_summary_hash": "output-summary-hash",
        "review_status": "accepted",
        "accepted_rejected_reason": "accepted",
        "opencode_job_manifest_path": "opencode/jobs/opencode_job_task_001.json",
        "opencode_run_record_path": "opencode/runs/opencode_job_task_001_run.json",
        "output_summary_path": "opencode/runs/opencode_job_task_001_outputs.json",
        "review_record_path": "reviews/review_task_001.json",
    }
    provenance_path.write_text(
        json.dumps(legacy_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    normalized = normalize_legacy_candidate_implementation_provenance(legacy_payload)
    provenance = read_legacy_candidate_implementation_provenance(provenance_path)

    assert "opencode_job_manifest_path" not in normalized
    assert normalized["candidate_harness_manifest_path"].startswith("opencode/jobs/")
    assert provenance.candidate_harness_manifest_path == (
        legacy_payload["opencode_job_manifest_path"]
    )
    assert provenance.opencode_job_manifest_path == legacy_payload["opencode_job_manifest_path"]
    assert provenance.output_summary_path == legacy_payload["output_summary_path"]


def _legacy_nat_trace_record() -> dict[str, object]:
    return {
        "schema_version": 1,
        "trace_id": "nat_trace_task_001",
        "agent_role": "implementation_planner",
        "model_profile": "openai/openai/gpt-5.5",
        "endpoint_class": "nat",
        "workflow_config_path": "configs/discovery/nat/implement_candidate.yaml",
        "function_name": "prepare_opencode_job_manifest",
        "input_artifact_ids": ["task_packets/task_001.json", "prompts/prompt_001.md"],
        "output_artifact_ids": ["opencode/jobs/opencode_job_task_001.json"],
        "proposed_command_or_task": "discover-implement-candidate",
        "permissions": ["read_artifacts", "write_opencode_manifests", "write_trace"],
        "status": "succeeded",
        "timestamp": "2026-05-20T00:00:00+00:00",
        "prompt_hash": "prompt-hash",
        "response_hash": "response-hash",
        "redaction_status": "passed",
        "telemetry": {"tokens": 128},
    }


def _legacy_opencode_run_record() -> dict[str, object]:
    output_summary = {
        "schema_version": 1,
        "output_summary_id": "opencode_job_task_001_outputs",
        "task_packet_id": "task_001",
        "prompt_hash": "prompt-hash",
        "input_artifact_hashes": {"task_packets/task_001.json": "task-hash"},
        "coding_agent_profile": "openai/openai/gpt-5.5",
        "run_dir": "artifacts/discovery/run_001",
        "workspace_path": "artifacts/discovery/run_001/opencode/task_001",
        "timeout_sec": 30,
        "command_template_hash": "command-template-hash",
        "redaction_status": "passed",
        "candidate_module_path": "candidate.py",
        "candidate_metadata_path": "candidate_metadata.json",
        "run_log_path": "run/opencode.log",
        "file_hash_manifest_path": "run/file_hashes.json",
        "opencode_session_output_reference": "run/opencode_session.jsonl",
        "opencode_session_output_hash": "session-hash",
        "validation_intent": {"review": "discover-review", "evaluation": "discover-evaluate"},
        "accepted_output_paths": [
            "candidate.py",
            "candidate_metadata.json",
            "run/opencode.log",
            "run/file_hashes.json",
        ],
        "output_hashes": {
            "candidate.py": "candidate-hash",
            "candidate_metadata.json": "metadata-hash",
            "run/opencode.log": "log-hash",
            "run/file_hashes.json": "manifest-hash",
        },
    }
    return {
        "schema_version": 1,
        "run_record_id": "opencode_job_task_001_run",
        "manifest_id": "opencode_job_task_001",
        "task_packet_id": "task_001",
        "prompt_hash": "prompt-hash",
        "input_artifact_hashes": {"task_packets/task_001.json": "task-hash"},
        "coding_agent_profile": "openai/openai/gpt-5.5",
        "run_dir": "artifacts/discovery/run_001",
        "workspace_path": "artifacts/discovery/run_001/opencode/task_001",
        "timeout_sec": 30,
        "command_template_hash": "command-template-hash",
        "redaction_status": "passed",
        "status": "succeeded",
        "started_at": "2026-05-20T00:00:00+00:00",
        "completed_at": "2026-05-20T00:00:01+00:00",
        "exit_code": 0,
        "timeout_exceeded": False,
        "run_log_path": "run/opencode.log",
        "file_hash_manifest_path": "run/file_hashes.json",
        "opencode_session_output_reference": "run/opencode_session.jsonl",
        "opencode_session_output_hash": "session-hash",
        "validation_intent": {"review": "discover-review", "evaluation": "discover-evaluate"},
        "accepted_output_paths": output_summary["accepted_output_paths"],
        "output_hashes": output_summary["output_hashes"],
        "output_summary": output_summary,
        "failure_category": None,
        "failure_reason": None,
    }
