# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ACP judge prompts, independent sessions, and plain summaries."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from inventory_agent import config
from inventory_agent.agent.acp_judge import ACPJudge
from inventory_agent.agent.prompts import build_judge_system_prompt
from inventory_agent.services.subagents.models import SubagentJob, SubagentJobStatus


class _FakeSubagents:
    """Persist review jobs without launching a model or ACP subprocess."""

    def __init__(self, response: str = "Experiment finished successfully.") -> None:
        self.response = response
        self.jobs: list[SubagentJob] = []
        self.dispatched: list[SubagentJob] = []

    def list_jobs(self, *, launch_metadata: dict[str, object]) -> list[SubagentJob]:
        return [job for job in self.jobs if all(
            job.launch_metadata.get(key) == value for key, value in launch_metadata.items()
        )]

    async def dispatch(self, name: str, task: str, *, launch_metadata: dict[str, object]) -> SubagentJob:
        job = SubagentJob(
            subagent=name, thread_id=f"review-{len(self.dispatched)}", prompt=task,
            launch_metadata=launch_metadata, status=SubagentJobStatus.DONE, response=self.response,
        )
        self.jobs.append(job)
        self.dispatched.append(job)
        return job

    async def wait_for_job(self, run_id: str) -> SubagentJob:
        return next(job for job in self.jobs if job.run_id == run_id)


def _review(judge: ACPJudge, *, event_id: str = "run-1", revision: int = 0) -> str:
    return asyncio.run(judge.review(
        "Evaluate the persisted experiment snapshot and call the appropriate lifecycle tool.",
        event_id=event_id, experiment_id="experiment-1", revision=revision,
    ))


def test_acp_judge_uses_original_prompt_and_returns_plain_summary(tmp_path: Path) -> None:
    subagents = _FakeSubagents()
    judge = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]

    assert _review(judge) == subagents.response
    assert len(subagents.dispatched) == 1
    job = subagents.dispatched[0]
    assert job.subagent == "judge"
    assert job.prompt.startswith(build_judge_system_prompt(tmp_path, config.get_config().subagents))
    assert "arena_judge" in job.prompt
    assert "judge" in job.prompt.lower() and "read-only" in job.prompt.lower()
    for name in (
        "list_experiment_metrics", "dispatch_experiment_development", "finish_experiment",
        "cancel_experiment", "block_experiment",
    ):
        assert name in job.prompt
    assert "Return exactly one JSON object" not in job.prompt
    assert job.launch_metadata == {
        "judge_event_id": "run-1", "judge_experiment_id": "experiment-1", "judge_revision": 0,
    }
    assert "experiment_id" not in job.launch_metadata


def test_acp_judge_reuses_completed_summary_after_restart(tmp_path: Path) -> None:
    subagents = _FakeSubagents()
    assert _review(ACPJudge(subagents, project_root=tmp_path)) == subagents.response  # type: ignore[arg-type]
    assert _review(ACPJudge(subagents, project_root=tmp_path)) == subagents.response  # type: ignore[arg-type]
    assert len(subagents.dispatched) == 1


def test_acp_judge_uses_fresh_sessions_for_other_events_and_recovery(tmp_path: Path) -> None:
    subagents = _FakeSubagents()
    judge = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]
    _review(judge)
    _review(judge, revision=1)
    _review(judge, event_id="run-2")
    assert len({job.thread_id for job in subagents.dispatched}) == 3
    assert [(job.launch_metadata["judge_event_id"], job.launch_metadata["judge_revision"])
            for job in subagents.dispatched] == [("run-1", 0), ("run-1", 1), ("run-2", 0)]


@pytest.mark.parametrize("status", [
    SubagentJobStatus.FAIL, SubagentJobStatus.INTERRUPTED, SubagentJobStatus.CANCELLED,
])
def test_acp_judge_does_not_redispatch_unsuccessful_review(tmp_path: Path, status: SubagentJobStatus) -> None:
    subagents = _FakeSubagents()
    subagents.jobs.append(SubagentJob(
        subagent="judge", prompt="Review experiment.", status=status, response="Backend unavailable.",
        launch_metadata={"judge_event_id": "run-1", "judge_experiment_id": "experiment-1", "judge_revision": 0},
    ))
    with pytest.raises(RuntimeError):
        _review(ACPJudge(subagents, project_root=tmp_path))  # type: ignore[arg-type]
    assert subagents.dispatched == []


def test_acp_judge_reads_cached_summary(tmp_path: Path) -> None:
    response_path = tmp_path / "review.md"
    response_path.write_text("Experiment finished successfully.", encoding="utf-8")
    subagents = _FakeSubagents()
    subagents.jobs.append(SubagentJob(
        subagent="judge", prompt="Review experiment.", status=SubagentJobStatus.DONE,
        response_path=str(response_path),
        launch_metadata={"judge_event_id": "run-1", "judge_experiment_id": "experiment-1", "judge_revision": 0},
    ))
    assert _review(ACPJudge(subagents, project_root=tmp_path)) == response_path.read_text()  # type: ignore[arg-type]
    assert subagents.dispatched == []
