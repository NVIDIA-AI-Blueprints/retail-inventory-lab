"""Phase 5 live OpenCode smoke coverage."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from inventory_lab.discovery.live_opencode_smoke import (
    _live_task_packet,
    run_live_nat_opencode_smoke,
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
