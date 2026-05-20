"""Regression tests for OpenCode harness redaction gates."""

from __future__ import annotations

from pathlib import Path

from inventory_lab.discovery.opencode_harness import OpenCodeHarnessConfig, run_opencode_harness
from tests.unit.test_opencode_harness import (
    FakeOpenCodeRunner,
    _candidate_metadata,
    _candidate_source,
    _manifest,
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
        prompt_text="Implement candidate.",
        hidden_seed_ids=[999_991],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "hidden_seed_access"
    assert result.run_record.redaction_status == "failed"
    assert result.accepted_artifact_dir is None


def test_opencode_harness_rejects_hidden_seed_in_session_output(tmp_path: Path) -> None:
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
        prompt_text="Implement candidate.",
        hidden_seed_ids=[999_991],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "hidden_seed_access"
    assert result.run_record.redaction_status == "failed"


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
        prompt_text="Implement candidate.",
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "hidden_seed_access"
    assert result.run_record.redaction_status == "failed"
