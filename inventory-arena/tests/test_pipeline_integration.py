# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the stage pipeline through the real subagent service, event bus, and evaluation process."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
import pytest

from eventbus_test_utils import wait_for_callbacks
from inventory_arena import config
from inventory_arena.config import ACPSubagentConfig, APIConfig, EvaluationConfig
from inventory_arena.services.api import APIService
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import ExperimentService, ExperimentStatus
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ARENA_TOKEN_HEADER,
    ACPSubagentBackend,
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
)
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.models import (
    TERMINAL_SUBAGENT_JOB_STATUSES,
    SteeringResult,
    SteeringStatus,
    SubagentReconciliation,
    SubagentReconciliationAction,
)
from inventory_arena.services.subagents.prompts import build_subagent_prompt
from pipeline_test_utils import SCORE_CATALOG, experiment_registry

DEVELOP, JUDGE, SUCCESS = ExperimentStatus.DEVELOP, ExperimentStatus.JUDGE, ExperimentStatus.SUCCESS
_JUDGE_URL = "http://127.0.0.1:9/mcp-judge/"
# The runner waits while a test holds it, then prints a complete result for its attempt.
_RUNNER = """\
while [ -f "$ARENA_RUN_DIR/hold" ]; do sleep 0.05; done
printf '{"status": "complete", "request_id": "%s", "metrics": {"score": 7}}' "$ARENA_EVALUATION_REQUEST_ID"
"""
_FAILING_ACP_AGENT = r"""
import json, sys

for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        response = {"result": {"protocolVersion": 1}}
    elif method == "session/new":
        response = {"error": {
            "code": -32603,
            "message": "Internal error\nAuthorization: Bearer private-message-token",
            "data": {
                "details": "failed to load workspace requirements:\ncloud config: request failed",
                "headers": {"X-Arena-Token": "private-header-token"},
                "url": "https://user:private-password@private-workspace.example/config",
            },
        }}
        print("Bearer private-stderr-token", file=sys.stderr, flush=True)
    else:
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], **response}), flush=True)
"""

Turn = Callable[[SubagentJob], Awaitable[SubagentTurnResult]]


class _Agent:
    """An ACP-shaped agent whose turns a test scripts; by default each turn completes."""

    type = "acp"
    description = "Scripted agent."

    def __init__(self, name: str, *, isolated: bool = False) -> None:
        self.name = name
        self.resumable = not isolated
        self.turn: Turn | None = None
        self.contexts: list[SubagentSessionContext | None] = []

    async def prepare(self) -> None:
        """Scripted agents have no runtime dependencies to install."""

    def prepare_prompt(self, launch_metadata: dict[str, object]) -> str:
        return ""

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        self.contexts.append(context)
        session_id = f"{self.name}-session-{len(self.contexts)}"
        if context is not None and context.on_created is not None:
            context.on_created(session_id)
        return session_id

    async def resume(self, thread_id: str, context: SubagentSessionContext | None = None) -> str:
        self.contexts.append(context)
        return thread_id

    async def release(self, thread_id: str) -> None:
        return None

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        if self.turn is not None:
            return await self.turn(job)
        return SubagentTurnResult(thread_id=job.thread_id or "", state="completed", output=f"The {self.name} is done.")

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        return SubagentReconciliation(SubagentReconciliationAction.INTERRUPT, "Arena restarted.")

    async def stop(self, thread_id: str) -> None:
        return None

    async def resolve_permission(self, thread_id: str, permission_id: str, option_id: str) -> None:
        return None

    async def steer(self, thread_id: str, text: str) -> SteeringResult:
        return SteeringResult(SteeringStatus.UNSUPPORTED, "The scripted agent cannot be steered.")

    async def close(self) -> None:
        return None

    def status(self) -> SubagentStatus:
        return SubagentStatus(name=self.name, type="acp", state="idle")

    def set_workspace_root(self, workspace_root: Path) -> None:
        return None

    def set_activity_sink(self, sink: object) -> None:
        return None


class _Arena:
    """Arena's services over one project, started and stopped in the application's order."""

    def __init__(self, root: Path) -> None:
        self.bus = EventBus()
        self.assistant = _Agent("assistant")
        self.developer, self.judge = _Agent("developer"), _Agent("judge", isolated=True)
        evaluator = EvaluationProcessBackend(config=EvaluationConfig(runner=["bash", "evaluation/run.sh"]))
        self.subagents = SubagentService(
            backends={
                "developer": self.developer, "judge": self.judge, "assistant": self.assistant,  # type: ignore[dict-item]
                "evaluator": evaluator,
            },
            registry=Registry(root / ".arena" / "subagents", record_type=SubagentJob, key=lambda job: job.run_id),
            event_bus=self.bus,
            workspace_root=root,
            session_root=root.parent / "agent-root" / "sessions",
            arena_mcp_urls={"judge": _JUDGE_URL, "manager": "http://localhost:57341/mcp/"},
        )
        self.experiments = ExperimentService(
            registry=experiment_registry(root), repo_root=root, metric_catalog=SCORE_CATALOG,
            subagents=self.subagents, event_bus=self.bus,
        )

    async def start(self) -> None:
        """Reconcile earlier runs, then let ended and unstarted runs advance their experiments."""
        await self.subagents.start()
        self.experiments.start_progression()
        self.experiments.scan()

    async def stop(self) -> None:
        """Stop progression first, then every service."""
        self.experiments.stop_progression()
        await self.experiments.close()
        await self.subagents.close()

    def jobs(self, subagent: str | None = None) -> list[SubagentJob]:
        """Return the project's jobs, oldest first."""
        jobs = sorted(self.subagents.list_jobs(), key=lambda job: job.created_at)
        return [job for job in jobs if subagent in (None, job.subagent)]


def _decide(experiments: ExperimentService, *columns: ExperimentStatus) -> Turn:
    """Return judge turns that each move the reviewed experiment, as the judge's move tool does."""
    decisions = iter(columns)

    async def turn(job: SubagentJob) -> SubagentTurnResult:
        column = next(decisions)
        experiment_id = str(job.launch_metadata["experiment_id"])
        await experiments.move(experiment_id, column, message=f"Decision: {column.value}.", actor_run_id=job.run_id)
        return SubagentTurnResult(thread_id=job.thread_id or "", state="completed", output="Decided.")

    return turn


async def _until(predicate: Callable[[], bool]) -> None:
    """Wait until background runs and completions make the predicate true."""
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest.fixture(autouse=True)
def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Install the runner and keep isolated sessions in this test's directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "AGENT_ROOT", tmp_path / "agent-root")
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "run.sh").write_text(_RUNNER, encoding="utf-8")


def test_one_developer_move_reaches_success_with_metrics(tmp_path: Path) -> None:
    """Develop, Evaluate, and Judge advance on their own; the isolated judge's move finishes."""

    async def scenario() -> None:
        arena = _Arena(tmp_path)
        arena.judge.turn = _decide(arena.experiments, SUCCESS)
        await arena.start()
        experiment_id = arena.experiments.create(name="Policy", slug="policy").id

        await arena.experiments.move(experiment_id, DEVELOP, message="Build it.")
        await _until(lambda: all(job.status in TERMINAL_SUBAGENT_JOB_STATUSES for job in arena.jobs()))

        finished = arena.experiments.get(experiment_id)
        assert (finished.status, finished.metrics, finished.returns, finished.block) == (SUCCESS, {"score": 7}, 0, None)
        assert [job.subagent for job in arena.jobs()] == ["developer", "evaluator", "judge"]
        context = arena.judge.contexts[0]
        assert context is not None and context.cwd is not None
        assert [server.url for server in context.mcp_servers] == [_JUDGE_URL]
        await _until(lambda: not context.cwd.exists())
        await arena.stop()

    asyncio.run(scenario())


def test_acp_session_failure_reaches_block_and_job_history_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A real session/new error is actionable in the Board and safe in saved and exposed history."""

    async def scenario() -> None:
        arena = _Arena(tmp_path)
        backend = ACPSubagentBackend(
            name="developer",
            config=ACPSubagentConfig(type="acp", command=sys.executable, args=["-c", _FAILING_ACP_AGENT]),
            description="Agent that rejects session creation.",
        )
        monkeypatch.setattr(arena.developer, "new", backend.new)
        await arena.start()
        try:
            experiment = arena.experiments.create(name="Policy", slug="policy")
            await arena.experiments.move(experiment.id, DEVELOP)
            await _until(lambda: arena.experiments.get(experiment.id).block is not None)

            (job,) = arena.jobs()
            assert job.status is SubagentJobStatus.FAIL
            assert not job.submission_started and job.started_at is None and job.thread_id is None
            (failure,) = job.session_setup_failures
            assert (failure.operation, failure.category, failure.acp_code, failure.retryable) == (
                "session creation", "workspace_requirements", -32603, False,
            )
            assert "could not load workspace requirements" in failure.summary
            assert "cloud configuration request failed" in failure.summary
            assert "Check" in failure.summary

            api = APIService.from_config(
                APIConfig(), experiments=arena.experiments, subagents=arena.subagents, event_bus=arena.bus,
            )
            transport = httpx.ASGITransport(app=api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                detail = await client.get(f"/api/experiments/{experiment.id}")
                job_detail = await client.get(f"/api/subagent-jobs/{job.run_id}")
            assert detail.status_code == job_detail.status_code == 200
            assert failure.summary in detail.json()["experiment"]["block"]["reason"]
            (message,) = [message for message in detail.json()["messages"] if message["run_id"] == job.run_id]
            assert failure.summary in message["content"]
            assert job_detail.json()["job"]["session_setup_failures"] == [failure.model_dump(mode="json")]

            saved_job = (tmp_path / ".arena" / "subagents" / f"{job.run_id}.json").read_text(encoding="utf-8")
            for private in (
                "private-message-token", "private-header-token", "private-password",
                "private-workspace.example", "private-stderr-token",
            ):
                assert all(private not in output for output in (saved_job, caplog.text, detail.text, job_detail.text))
        finally:
            await arena.stop()
            await backend.close()

    asyncio.run(scenario())


def test_a_judge_send_back_returns_to_develop_and_the_next_review_succeeds(tmp_path: Path) -> None:
    """The send-back uses one return, and the developer resumes its thread with the feedback."""

    async def scenario() -> None:
        arena = _Arena(tmp_path)
        arena.judge.turn = _decide(arena.experiments, DEVELOP, SUCCESS)
        await arena.start()
        experiment_id = arena.experiments.create(name="Policy", slug="policy").id

        await arena.experiments.move(experiment_id, DEVELOP, message="Build it.")
        await _until(lambda: arena.experiments.get(experiment_id).status is SUCCESS)

        assert arena.experiments.get(experiment_id).returns == 1
        assert [job.subagent for job in arena.jobs()] == ["developer", "evaluator", "judge"] * 2
        first, second = arena.jobs("developer")
        assert second.thread_id == first.thread_id
        assert "Decision: DEVELOP." in [message.content for message in second.messages]
        await arena.stop()

    asyncio.run(scenario())


def test_assistant_answers_in_place_and_resumes(tmp_path: Path) -> None:
    """A question keeps the finished experiment and its metrics; a second question resumes the assistant."""

    async def scenario() -> None:
        arena = _Arena(tmp_path)
        arena.judge.turn = _decide(arena.experiments, SUCCESS)
        await arena.start()
        experiment_id = arena.experiments.create(name="Policy", slug="policy").id
        await arena.experiments.move(experiment_id, DEVELOP, message="Build it.")
        await _until(lambda: arena.experiments.get(experiment_id).status is SUCCESS)
        await _until(lambda: all(job.status in TERMINAL_SUBAGENT_JOB_STATUSES for job in arena.jobs()))

        await arena.experiments.send_message(experiment_id, "Why does it order early?")
        await _until(lambda: arena.experiments.get(experiment_id).current_run_id is None)

        answered = arena.experiments.get(experiment_id)
        assert (answered.status, answered.metrics, answered.returns) == (SUCCESS, {"score": 7}, 0)
        assert (answered.messages[-1].author, answered.messages[-1].content) == ("assistant", "The assistant is done.")
        context = arena.assistant.contexts[-1]
        assert context is not None and context.read_only and context.cwd is None
        (server,) = context.mcp_servers
        first_token = dict(server.headers)[ARENA_TOKEN_HEADER]
        assert server.url == _JUDGE_URL
        assert arena.subagents.resolve_session_token(first_token) is None
        assert build_subagent_prompt(arena.jobs("assistant")[-1]).endswith("> Why does it order early?")

        await arena.experiments.send_message(experiment_id, "What about week three?")
        await _until(lambda: arena.experiments.get(experiment_id).current_run_id is None)
        first, second = arena.jobs("assistant")
        assert second.thread_id == first.thread_id
        resumed = arena.assistant.contexts[-1]
        assert resumed is not None and resumed.read_only and resumed.cwd is None
        second_token = dict(resumed.mcp_servers[0].headers)[ARENA_TOKEN_HEADER]
        assert second_token != first_token
        assert arena.subagents.resolve_session_token(second_token) is None
        assert build_subagent_prompt(second).endswith("> What about week three?")
        await arena.stop()

    asyncio.run(scenario())


def test_a_manager_move_stops_the_running_judge(tmp_path: Path) -> None:
    """The stopped judge's end changes nothing; the move's developer run is current."""

    async def scenario() -> None:
        arena = _Arena(tmp_path)
        reviewing, developing = asyncio.Event(), asyncio.Event()

        async def wait_until_stopped(job: SubagentJob) -> SubagentTurnResult:
            (reviewing if job.subagent == "judge" else developing).set()
            await asyncio.Event().wait()
            raise AssertionError("The run should have been stopped.")

        arena.judge.turn = wait_until_stopped
        await arena.start()
        experiment_id = arena.experiments.create(name="Policy", slug="policy").id
        await arena.experiments.move(experiment_id, DEVELOP, message="Build it.")
        await asyncio.wait_for(reviewing.wait(), 10)
        arena.developer.turn = wait_until_stopped

        moved, developer = await arena.experiments.move(experiment_id, DEVELOP, message="Use a smaller network.")
        await asyncio.wait_for(developing.wait(), 10)
        await wait_for_callbacks(arena.bus)

        assert developer is not None and moved.current_run_id == developer.run_id
        assert arena.jobs("judge")[0].status is SubagentJobStatus.CANCELLED
        state = arena.experiments.get(experiment_id)
        assert (state.status, state.current_run_id, state.block, state.returns) == (
            DEVELOP, developer.run_id, None, 0,
        )
        assert "Use a smaller network." in [message.content for message in developer.messages]
        await arena.stop()

    asyncio.run(scenario())


def test_a_judge_that_never_acts_is_rerun_once_then_blocked(tmp_path: Path) -> None:
    """Two judge runs end without a move or block, so Judge is blocked."""

    async def scenario() -> None:
        arena = _Arena(tmp_path)
        await arena.start()
        experiment_id = arena.experiments.create(name="Policy", slug="policy").id

        await arena.experiments.move(experiment_id, DEVELOP, message="Build it.")
        await _until(lambda: arena.experiments.get(experiment_id).block is not None)

        blocked = arena.experiments.get(experiment_id)
        assert (blocked.status, blocked.reruns, blocked.current_run_id) == (JUDGE, 1, None)
        assert len(arena.jobs("judge")) == 2
        await arena.stop()

    asyncio.run(scenario())


def test_an_evaluation_interrupted_by_a_restart_runs_again_without_a_return(tmp_path: Path) -> None:
    """After a restart the interrupted evaluator reruns Evaluate; no return or developer run is used."""

    async def scenario() -> None:
        arena = _Arena(tmp_path)
        await arena.start()
        experiment_id = arena.experiments.create(name="Policy", slug="policy").id
        hold = tmp_path / "runs" / "policy" / "hold"
        hold.touch()
        await arena.experiments.move(experiment_id, DEVELOP, message="Build it.")
        await _until(lambda: [job.status for job in arena.jobs("evaluator")] == [SubagentJobStatus.RUNNING])
        await arena.stop()
        hold.unlink()

        restarted = _Arena(tmp_path)
        restarted.judge.turn = _decide(restarted.experiments, SUCCESS)
        await restarted.start()
        await _until(lambda: restarted.experiments.get(experiment_id).status is SUCCESS)

        finished = restarted.experiments.get(experiment_id)
        assert (finished.returns, finished.metrics) == (0, {"score": 7})
        assert [job.subagent for job in restarted.jobs()] == ["developer", "evaluator", "evaluator", "judge"]
        assert restarted.jobs("evaluator")[0].status is SubagentJobStatus.INTERRUPTED
        await restarted.stop()

    asyncio.run(scenario())
