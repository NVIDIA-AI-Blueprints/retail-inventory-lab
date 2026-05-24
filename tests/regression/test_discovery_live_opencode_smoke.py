"""Phase 5 live OpenCode smoke coverage."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from inventory_lab.discovery.live_opencode_smoke import (
    _hello_world_task_packet,
    _live_task_packet,
    _scoped_credential_from_env_file,
    run_live_nat_opencode_smoke,
    run_live_opencode_hello_world_smoke,
    run_live_opencode_smoke,
)
from inventory_lab.discovery.prompts import stable_hash


def test_live_task_packet_uses_canonical_review_hash() -> None:
    task_packet = _live_task_packet(
        created_at="2026-05-20T00:00:00+00:00",
        prompt_hash="hash-prompt",
    )
    payload = task_packet.model_dump(mode="json")
    expected_hash = payload["task_packet_hash"]
    payload["task_packet_hash"] = "pending"
    payload.pop("schema_version", None)

    assert stable_hash(payload) == expected_hash


def test_live_smoke_task_packets_cite_context_and_contracts() -> None:
    packets = [
        _live_task_packet(
            created_at="2026-05-20T00:00:00+00:00",
            prompt_hash="hash-prompt",
        ),
        _hello_world_task_packet(
            created_at="2026-05-20T00:00:00+00:00",
            prompt_hash="hash-prompt",
        ),
    ]

    for packet in packets:
        context_hash = packet.context_pack_ref["context_pack_hash"]
        assert packet.input_artifact_hashes["context/context_pack.json"] == context_hash
        assert packet.context_pack_ref["context_pack_artifact_id"] == "context/context_pack.json"
        assert "context_pack" in packet.context_pack_budget_report
        assert "task_packet" in packet.budget_report
        assert packet.budget_report["task_packet"].emitted_chars <= (
            packet.budget_report["task_packet"].max_total_chars
        )
        assert packet.contract_refs["candidate_api_contract"]["hash"] == stable_hash(
            packet.candidate_api_contract
        )
        assert packet.contract_refs["governance_constraints"]["hash"] == stable_hash(
            packet.governance_constraints
        )
        assert packet.contract_refs["evaluation_plan"]["hash"] == stable_hash(
            packet.evaluation_plan
        )


def test_scoped_credential_from_env_file_does_not_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "inf_key"
    monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{key}='scoped-secret'\n", encoding="utf-8")

    with _scoped_credential_from_env_file(env_file, key) as value:
        assert value == "scoped-secret"
        assert os.environ[key] == "scoped-secret"

    assert key not in os.environ


def test_scoped_credential_preserves_existing_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "inf_key"
    monkeypatch.setenv(key, "already-set")
    env_file = tmp_path / ".env"
    env_file.write_text(f"{key}='ignored'\n", encoding="utf-8")

    with _scoped_credential_from_env_file(env_file, key) as value:
        assert value == "already-set"

    assert os.environ[key] == "already-set"


@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("INVENTORY_LAB_RUN_LIVE_OPENCODE") != "1",
    reason="set INVENTORY_LAB_RUN_LIVE_OPENCODE=1 to run the real OpenCode smoke",
)
def test_live_opencode_smoke_generates_candidate_source(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    result = run_live_opencode_smoke(
        run_dir=tmp_path / "run",
        repo_root=repo_root,
        env_file=Path(".env"),
        timeout_sec=180,
    )

    candidate_source = result.candidate_path.read_text(encoding="utf-8")
    assert result.harness_result.run_record.status == "succeeded"
    assert "CANDIDATE_GENERATED_BY_OPENCODE" in candidate_source
    assert "class CandidatePolicy" in candidate_source
    assert result.generated_code_hash
    assert result.status_path.exists()


@pytest.mark.live
@pytest.mark.smoke
@pytest.mark.skipif(
    os.environ.get("INVENTORY_LAB_RUN_LIVE_OPENCODE_HELLO_WORLD") != "1",
    reason=(
        "set INVENTORY_LAB_RUN_LIVE_OPENCODE_HELLO_WORLD=1 to run the real "
        "OpenCode hello-world smoke"
    ),
)
def test_live_opencode_hello_world_smoke_writes_program_at_workspace_root(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    result = run_live_opencode_hello_world_smoke(
        run_dir=tmp_path / "run",
        repo_root=repo_root,
        env_file=Path(".env"),
        timeout_sec=180,
    )

    program_source = result.workspace_program_path.read_text(encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(result.workspace_program_path)],
        capture_output=True,
        check=True,
        text=True,
        timeout=5,
    )

    assert result.harness_result.run_record.status == "succeeded"
    assert result.workspace_program_path.parent == Path(
        result.harness_result.manifest.workspace_path
    )
    assert result.workspace_program_path.name == "hello-world.py"
    assert result.accepted_program_path.exists()
    assert "HELLO_WORLD_GENERATED_BY_OPENCODE" in program_source
    assert completed.stdout.strip() == "hello world"
    assert result.generated_code_hash
    assert result.status_path.exists()


@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("INVENTORY_LAB_RUN_LIVE_NAT_OPENCODE") != "1",
    reason="set INVENTORY_LAB_RUN_LIVE_NAT_OPENCODE=1 to run live NAT plus OpenCode",
)
def test_live_nat_opencode_smoke_runs_cli_and_generates_candidate_source(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    result = run_live_nat_opencode_smoke(
        run_dir=tmp_path / "run",
        repo_root=repo_root,
        env_file=Path(".env"),
        timeout_sec=300,
    )

    candidate_source = result.candidate_path.read_text(encoding="utf-8")
    assert result.implementation_result.nat_result.traces
    assert result.implementation_result.opencode_result.run_record.status == "succeeded"
    assert result.implementation_result.review_result is not None
    assert result.implementation_result.review_result.review_record.review_status == "accepted"
    assert result.implementation_result.evaluation_result is not None
    assert result.implementation_result.evaluation_result.score.status == "passed"
    assert "CANDIDATE_GENERATED_BY_OPENCODE" in candidate_source
    assert "CANDIDATE_METADATA" in candidate_source
    assert result.generated_code_hash
    assert result.status_path.exists()
