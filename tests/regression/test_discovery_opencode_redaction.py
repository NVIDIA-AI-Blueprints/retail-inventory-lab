"""Regression tests for OpenCode harness redaction gates."""

from __future__ import annotations

from pathlib import Path

from inventory_lab.discovery.models import contract_diagnostic
from inventory_lab.discovery.opencode_harness import OpenCodeHarnessConfig, run_opencode_harness
from tests.unit.test_opencode_harness import (
    FakeOpenCodeRunner,
    _candidate_metadata,
    _candidate_source,
    _manifest,
    _prompt_text,
    _task_packet,
)


def test_opencode_harness_rejects_hidden_seed_in_accepted_output(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
            "notes.md": "accidentally exposed hidden seed 999991",
        }
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[999_991],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "hidden_seed_access"
    assert result.run_record.redaction_status == "failed"
    assert result.accepted_artifact_dir is None


def test_opencode_harness_redacts_hidden_seed_in_session_output(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
        },
        session_output='{"event":"debug","seed":999991}\n',
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[999_991],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "succeeded"
    assert result.run_record.failure_category is None
    assert result.run_record.redaction_status == "passed"


def test_opencode_harness_rejects_configured_credential_in_output(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "credential-value")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
            "notes.md": "credential-value",
        }
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "hidden_seed_access"
    assert result.run_record.redaction_status == "failed"


def test_contract_diagnostic_payload_redacts_hidden_and_credential_values() -> None:
    diagnostic = contract_diagnostic(
        code="OPENCODE_TRACE_REDACTION_CHECK",
        severity="error",
        classification_impact="blocked_artifact_contract",
        missing_or_invalid_field="opencode_session_output",
        producer="run/opencode_session.jsonl",
        consumer="OpenCode harness redaction audit",
        owner="OpenCode output redaction contract",
        owning_contract="src/inventory_lab/discovery/opencode_harness.py",
        path_or_command="hidden_stress/scenario.yaml",
        redacted_remediation_hint=(
            "trace included hidden seed 999991 and authorization bearer sk-secret00000000"
        ),
        hidden_seed_ids=[999_991],
    )
    payload = diagnostic.model_dump_json()

    assert "999991" not in payload
    assert "sk-secret" not in payload
    assert "hidden_stress/scenario.yaml" not in payload
    assert "hidden_stress" not in payload
    assert "[REDACTED_HIDDEN_SEED]" in payload
    assert "[REDACTED_CREDENTIAL]" in payload
    assert "[REDACTED_HIDDEN_DETAIL]/[REDACTED_HIDDEN_DETAIL]" in payload
