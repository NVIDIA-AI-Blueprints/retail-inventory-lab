"""Tests for isolated ACP review sessions and validated judge decisions."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_agent.agent.judge import ACPJudge, JudgeDecision
from inventory_agent.services.subagents.models import SubagentJob, SubagentJobStatus


class _FakeSubagents:
    """Persist review jobs without launching a model or ACP subprocess."""

    def __init__(self, response: str = '{"action":"cancel"}') -> None:
        self.response = response
        self.jobs: list[SubagentJob] = []
        self.dispatched: list[SubagentJob] = []
        self.waited: list[str] = []

    def list_jobs(self, *, launch_metadata: dict[str, object] | None = None) -> list[SubagentJob]:
        return [
            job for job in self.jobs
            if launch_metadata is None
            or all(job.launch_metadata.get(key) == value for key, value in launch_metadata.items())
        ]

    async def dispatch(
        self, subagent_name: str, task: str, *, launch_metadata: dict[str, object]
    ) -> SubagentJob:
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=f"review-thread-{len(self.dispatched)}",
            prompt=task,
            launch_metadata=launch_metadata,
            status=SubagentJobStatus.DONE,
            response=self.response,
        )
        self.jobs.append(job)
        self.dispatched.append(job)
        return job

    async def wait_for_job(self, run_id: str) -> SubagentJob:
        self.waited.append(run_id)
        return next(job for job in self.jobs if job.run_id == run_id)


def _review(judge: ACPJudge, *, event_id: str = "run-1", revision: int = 0) -> JudgeDecision:
    return asyncio.run(judge.review(
        "Evidence snapshot: the experiment has completed.",
        event_id=event_id,
        experiment_id="experiment-1",
        revision=revision,
    ))


@pytest.mark.parametrize("payload", [
    {"action": "dispatch", "prompt": "Complete the evaluation."},
    {"action": "dispatch", "prompt": "Complete the evaluation.", "thread_id": "developer-1"},
    {"action": "finish", "metrics": {"reward": 1_250_000}},
    {"action": "finish", "metrics": {}},
    {"action": "cancel"},
    {"action": "block", "message": "Restore the unavailable dependency."},
])
def test_judge_decision_accepts_one_action_with_its_payload(payload: dict[str, object]) -> None:
    decision = JudgeDecision.model_validate(payload)
    assert decision.action == payload["action"]


@pytest.mark.parametrize("payload", [
    {},
    {"action": "delete"},
    {"action": "dispatch"},
    {"action": "dispatch", "prompt": ""},
    {"action": "dispatch", "prompt": "   "},
    {"action": "dispatch", "prompt": "Retry", "metrics": {}},
    {"action": "finish"},
    {"action": "finish", "metrics": {}, "thread_id": "developer-1"},
    {"action": "finish", "metrics": {"reward": "1.0"}},
    {"action": "finish", "metrics": {"reward": True}},
    {"action": "finish", "metrics": {"reward": float("inf")}},
    {"action": "cancel", "prompt": "Run another job."},
    {"action": "block"},
    {"action": "block", "message": "   "},
    {"action": "block", "message": "Restore service.", "metrics": {}},
    {"action": "cancel", "experiment_id": "another-experiment"},
    {"action": "cancel", "actions": [{"action": "finish"}]},
])
def test_judge_decision_rejects_missing_or_inappropriate_payload(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        JudgeDecision.model_validate(payload)


@pytest.mark.parametrize("response", [
    '{"action":"finish","metrics":{"reward":1250000}}',
    '```json\n{"action":"finish","metrics":{"reward":1250000}}\n```',
])
def test_acp_judge_dispatches_isolated_review_with_validated_response(tmp_path: Path, response: str) -> None:
    subagents = _FakeSubagents(response)
    judge = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]

    decision = _review(judge)

    assert decision.action == "finish"
    assert decision.metrics == {"reward": 1_250_000}
    assert len(subagents.dispatched) == 1
    job = subagents.dispatched[0]
    assert job.subagent == "judge"
    assert job.launch_metadata == {
        "judge_event_id": "run-1",
        "judge_experiment_id": "experiment-1",
        "judge_revision": 0,
    }
    assert "experiment_id" not in job.launch_metadata
    assert "# Inventory Agent Experiment Judge" in job.prompt
    assert "Evidence snapshot" in job.prompt
    assert str(tmp_path) in job.prompt
    assert subagents.waited == [job.run_id]


@pytest.mark.parametrize("response", [
    "The review is complete.",
    'Here is the decision: {"action":"cancel"}',
    '{"action":"cancel"} Additional commentary',
    '```json\n{"action":"cancel"}\n```\nMore text',
    '[{"action":"cancel"}]',
    '{"action":"finish"}',
    '{"action":"cancel","experiment_id":"another-experiment"}',
    '{"action":"cancel","prompt":"Run another job"}',
])
def test_acp_judge_rejects_unstructured_or_invalid_output(tmp_path: Path, response: str) -> None:
    judge = ACPJudge(_FakeSubagents(response), project_root=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _review(judge)


def test_acp_judge_reuses_persisted_review_after_restart(tmp_path: Path) -> None:
    subagents = _FakeSubagents()
    first = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]
    assert _review(first).action == "cancel"

    restarted = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]
    assert _review(restarted).action == "cancel"

    assert len(subagents.dispatched) == 1
    assert subagents.waited == [subagents.dispatched[0].run_id] * 2


def test_acp_judge_uses_fresh_sessions_for_other_events_and_recovery(tmp_path: Path) -> None:
    subagents = _FakeSubagents()
    judge = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]

    _review(judge)
    _review(judge, revision=1)
    _review(judge, event_id="run-2")

    assert len(subagents.dispatched) == 3
    assert len({job.thread_id for job in subagents.dispatched}) == 3
    assert [(job.launch_metadata["judge_event_id"], job.launch_metadata["judge_revision"])
            for job in subagents.dispatched] == [("run-1", 0), ("run-1", 1), ("run-2", 0)]


def test_acp_judge_does_not_reuse_an_unrelated_developer_job(tmp_path: Path) -> None:
    subagents = _FakeSubagents()
    subagents.jobs.append(SubagentJob(
        subagent="developer",
        prompt="Unrelated development job.",
        response='{"action":"finish","metrics":{}}',
        status=SubagentJobStatus.DONE,
        launch_metadata={
            "judge_event_id": "run-1", "judge_experiment_id": "experiment-1", "judge_revision": 0,
        },
    ))
    judge = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]

    assert _review(judge).action == "cancel"
    assert len(subagents.dispatched) == 1
    assert subagents.dispatched[0].subagent == "judge"


@pytest.mark.parametrize("status", [
    SubagentJobStatus.FAIL, SubagentJobStatus.INTERRUPTED, SubagentJobStatus.CANCELLED,
])
def test_acp_judge_rejects_unsuccessful_persisted_review(tmp_path: Path, status: SubagentJobStatus) -> None:
    subagents = _FakeSubagents()
    subagents.jobs.append(SubagentJob(
        subagent="judge", prompt="Review experiment.", status=status,
        response='{"action":"cancel"}',
        launch_metadata={
            "judge_event_id": "run-1", "judge_experiment_id": "experiment-1", "judge_revision": 0,
        },
    ))
    judge = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError):
        _review(judge)
    assert subagents.dispatched == []


def test_acp_judge_reads_cached_completed_response(tmp_path: Path) -> None:
    response_path = tmp_path / "review.json"
    response_path.write_text('{"action":"cancel"}', encoding="utf-8")
    subagents = _FakeSubagents()
    subagents.jobs.append(SubagentJob(
        subagent="judge", prompt="Review experiment.", status=SubagentJobStatus.DONE,
        response_path=str(response_path),
        launch_metadata={
            "judge_event_id": "run-1", "judge_experiment_id": "experiment-1", "judge_revision": 0,
        },
    ))
    judge = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]

    assert _review(judge).action == "cancel"
    assert subagents.dispatched == []
