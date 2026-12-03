# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live steering end to end: real services, a real ACP agent process, and Arena's entry points.

Each test wires Arena's services as the application does (one event bus, a subagent service with a real
ACP developer backend and the real evaluation process backend, and an experiment service) over one
temporary project. ``steering_agent.py`` runs as the developer agent, and each test reads what that
process received from the event log it writes. Evaluation is held, so a pipeline that moves on stops
cleanly in Evaluate. The REST route is called through an ASGI transport and the MCP tool through FastMCP's
in-memory client, because both must share the event loop that owns the agent connection.

The last tests cover a message that arrives while a move or a stop replaces the run, and a message during the
judge's review, which is steered like any other ACP run.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
from fastmcp import Client

from inventory_arena import config
from inventory_arena.config import ACPSubagentConfig, APIConfig, EvaluationConfig
from inventory_arena.services.api.mcp import build_mcp_server
from inventory_arena.services.api.service import APIService
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import ExperimentService, ExperimentStatus
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ACPSubagentBackend,
    ConversationMessage,
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
)
from inventory_arena.services.subagents.backends.acp import backend as acp_backend
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.models import SteeringResult, SteeringStatus
from pipeline_test_utils import SCORE_CATALOG, experiment_registry

DEVELOP, EVALUATE, JUDGE = ExperimentStatus.DEVELOP, ExperimentStatus.EVALUATE, ExperimentStatus.JUDGE
RUNNING, DONE = SubagentJobStatus.RUNNING, SubagentJobStatus.DONE
_AGENT = Path(__file__).with_name("steering_agent.py")
_DEADLINE_SECONDS = 10
# Evaluation waits while its run directory holds a file named hold, so an experiment that reaches Evaluate
# stays there until a test removes the file.
_RUNNER = """\
while [ -f "$ARENA_RUN_DIR/hold" ]; do sleep 0.05; done
printf '{"status": "complete", "request_id": "%s", "metrics": {"score": 7}}' "$ARENA_EVALUATION_REQUEST_ID"
"""
_T = TypeVar("_T")


class _Arena:
    """Arena's services over one project, with real ACP processes as the developer and, optionally, the judge."""

    def __init__(self, root: Path, *agent_args: str, judge: bool = False) -> None:
        self.root = root
        self.log = root / "developer.jsonl"
        self.judge_log = root / "judge.jsonl"
        self.release = root / "developer.release"
        self.bus = EventBus()
        self.developer = ACPSubagentBackend(
            name="developer",
            config=ACPSubagentConfig(
                type="acp",
                command=sys.executable,
                args=[str(_AGENT), "--log", str(self.log), "--release-file", str(self.release), *agent_args],
            ),
            description="Developer",
        )
        backends: dict[str, Any] = {
            "developer": self.developer,
            "evaluator": EvaluationProcessBackend(config=EvaluationConfig(runner=["bash", "evaluation/run.sh"])),
        }
        if judge:
            backends["judge"] = ACPSubagentBackend(
                name="judge",
                config=ACPSubagentConfig(
                    type="acp", command=sys.executable, args=[str(_AGENT), "--log", str(self.judge_log), "--http-mcp"],
                ),
                description="Judge",
            )
        self.subagents = SubagentService(
            backends=backends,
            registry=Registry(root / ".arena" / "subagents", record_type=SubagentJob, key=lambda job: job.run_id),
            event_bus=self.bus,
            workspace_root=root,
            session_root=root.parent / "sessions",
            arena_mcp_urls={"judge": "http://127.0.0.1:9/mcp-judge/"},
        )
        self.experiments = ExperimentService(
            registry=experiment_registry(root), repo_root=root, metric_catalog=SCORE_CATALOG,
            subagents=self.subagents, event_bus=self.bus,
        )
        self.api = APIService.from_config(
            APIConfig(), experiments=self.experiments, subagents=self.subagents, event_bus=self.bus,
        )
        self._clients = AsyncExitStack()
        self._rest: httpx.AsyncClient | None = None
        self._mcp: Client[Any] | None = None

    async def start(self) -> None:
        """Start the services in the application's order."""
        await self.subagents.start()
        self.experiments.start_progression()
        self.experiments.scan()

    async def stop(self) -> None:
        """Stop the services, then make sure that no agent process outlives them."""
        pids = [event["pid"] for log in (self.log, self.judge_log) for event in self.events("start", log=log)]
        try:
            await self._clients.aclose()
            self.experiments.stop_progression()
            await self.experiments.close()
            await self.subagents.close()
            await self.api.close()
        finally:
            await _reap(pids)

    def events(self, kind: str | None = None, *, log: Path | None = None) -> list[dict[str, Any]]:
        """Return what an agent process has logged so far, oldest first, optionally of one kind."""
        try:
            text = (log or self.log).read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        # A line is complete once its newline is there; anything after the last newline is skipped.
        events = [json.loads(line) for line in text.split("\n")[:-1]]
        return [event for event in events if kind in (None, event["event"])]

    def jobs(self, subagent: str | None = None) -> list[SubagentJob]:
        """Return the project's runs, oldest first."""
        jobs = sorted(self.subagents.list_jobs(), key=lambda job: job.created_at)
        return [job for job in jobs if subagent in (None, job.subagent)]

    def conversation(self, experiment_id: str) -> list[ConversationMessage]:
        """Return the experiment's conversation."""
        return self.experiments.get_messages(experiment_id)

    def user_messages(self, experiment_id: str) -> list[str]:
        """Return what users said in the experiment, oldest first."""
        return [message.content for message in self.conversation(experiment_id) if message.author == "user"]

    def arena_notices(self, experiment_id: str) -> list[ConversationMessage]:
        """Return every notice Arena added to the experiment's conversation."""
        return [message for message in self.conversation(experiment_id) if message.author == "arena"]

    def steering_notices(self, experiment_id: str) -> list[ConversationMessage]:
        """Return the notices that explain a steering message."""
        return [message for message in self.arena_notices(experiment_id) if message.id.startswith("steering:")]

    def steerable(self, experiment_id: str) -> bool:
        """Return whether the agent process serving the experiment's current run can be steered."""
        run_id = self.experiments.get(experiment_id).current_run_id
        thread_id = self.subagents.get_job(run_id).thread_id if run_id is not None else None
        return thread_id is not None and self.developer.supports_steering(thread_id)

    def job_status(self, run_id: str) -> SubagentJobStatus:
        """Return where a run stands."""
        return self.subagents.get_job(run_id).status

    def create_experiment(self, slug: str = "policy", parent_id: str | None = None) -> str:
        """Create an experiment whose evaluation, once it starts, keeps running."""
        experiment = self.experiments.create(name=slug.title(), slug=slug, parent_id=parent_id)
        (self.root / experiment.run_dir_path / "hold").touch()
        return experiment.id

    async def develop(self, message: str = "Build the policy.") -> tuple[str, SubagentJob]:
        """Move a new experiment to Develop and wait until the developer's turn is running."""
        experiment_id = self.create_experiment()
        _, run = await self.experiments.move(experiment_id, DEVELOP, message=message)
        assert run is not None
        await self.turn_started()
        return experiment_id, run

    async def turn_started(self, turns: int = 1) -> None:
        """Wait until the developer process has started its nth turn; only then can the turn be steered."""
        await _until(lambda: len(self.events("prompt")) >= turns, f"the developer to start turn {turns}")

    async def reach_judge(self) -> str:
        """Run an experiment through Develop and Evaluate until its judge's turn is running."""
        experiment_id, _ = await self.develop()
        self.release.touch()
        await _until(lambda: self.experiments.get(experiment_id).status is EVALUATE, "Evaluate to start")
        (self.root / self.experiments.get(experiment_id).run_dir_path / "hold").unlink()
        await _until(lambda: self.experiments.get(experiment_id).status is JUDGE, "Judge to start")
        await _until(lambda: self.events("prompt", log=self.judge_log), "the judge to start its turn")
        return experiment_id

    async def send(self, entry: str, experiment_id: str, content: str, message_id: str) -> dict[str, Any]:
        """Send a user message through the service, the REST route, or the MCP tool; return the stored message."""
        if entry == "service":
            message = await self.experiments.send_message(experiment_id, content, message_id=message_id)
            return message.model_dump(mode="json")
        if entry == "rest":
            if self._rest is None:
                transport = httpx.ASGITransport(app=self.api.app)
                self._rest = await self._clients.enter_async_context(
                    httpx.AsyncClient(transport=transport, base_url="http://arena")
                )
            response = await self._rest.post(
                f"/api/experiments/{experiment_id}/messages", json={"content": content, "message_id": message_id},
            )
            assert response.status_code == 200, response.text
            return dict(response.json())
        if self._mcp is None:
            self._mcp = await self._clients.enter_async_context(
                Client(build_mcp_server(self.experiments, self.subagents))
            )
        result = await self._mcp.call_tool(
            "add_experiment_message", {"experiment_id": experiment_id, "content": content, "message_id": message_id},
        )
        return dict(json.loads(result.data))


@contextlib.asynccontextmanager
async def _arena(root: Path, *agent_args: str, judge: bool = False) -> AsyncIterator[_Arena]:
    """Run Arena's services over a project, and always stop them and the agent processes afterwards."""
    arena = _Arena(root, *agent_args, judge=judge)
    await arena.start()
    try:
        yield arena
    finally:
        await arena.stop()


def _run(scenario: Awaitable[_T]) -> _T:
    """Run a scenario with an overall limit; a stuck one is cancelled, which stops Arena's services."""

    async def limited() -> _T:
        async with asyncio.timeout(3 * _DEADLINE_SECONDS):
            return await scenario

    return asyncio.run(limited())


async def _until(predicate: Callable[[], object], what: str) -> None:
    """Poll until a condition holds, failing with a description once the deadline passes."""
    try:
        async with asyncio.timeout(_DEADLINE_SECONDS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"Timed out waiting for {what}.") from None


async def _reap(pids: list[int]) -> None:
    """Fail if an agent process is still alive after its backend closed, and kill it so none leaks."""
    leaked = []
    for pid in pids:
        try:
            async with asyncio.timeout(2):
                while True:
                    os.kill(pid, 0)
                    await asyncio.sleep(0.02)
        except ProcessLookupError:
            continue
        except TimeoutError:
            leaked.append(pid)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)
    assert not leaked, f"Agent processes outlived Arena's services: {leaked}"


@pytest.fixture(autouse=True)
def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Install the evaluation runner and keep every session directory in this test's project."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "AGENT_ROOT", tmp_path / "agent-root")
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "run.sh").write_text(_RUNNER, encoding="utf-8")


## A. THE AGENT ADVERTISES STEERING


@pytest.mark.parametrize("entry", ["service", "rest", "mcp"])
def test_a_message_steers_the_running_agent_and_the_run_ends_done(tmp_path: Path, entry: str) -> None:
    """The message reaches the running turn as a steering request, not as a prompt, and nothing else starts."""

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            experiment_id, run = await arena.develop()
            assert arena.steerable(experiment_id)

            stored = await arena.send(entry, experiment_id, "Use fewer layers.", "steer-1")

            await _until(lambda: arena.experiments.get(experiment_id).status is EVALUATE, "Evaluate to start")
            job = arena.subagents.get_job(run.run_id)
            conversation = arena.conversation(experiment_id)
            (prompt,) = arena.events("prompt")
            (steer,) = arena.events("steer")
            assert (stored["id"], stored["author"], stored["content"]) == ("steer-1", "user", "Use fewer layers.")
            assert arena.user_messages(experiment_id) == ["Build the policy.", "Use fewer layers."]
            assert arena.arena_notices(experiment_id) == []
            worker = next(message for message in conversation if message.id == f"worker:{run.run_id}")
            assert worker.author == "developer" and "Steered with: Use fewer layers." in worker.content
            assert job.status is DONE and job.response == worker.content
            assert "Build the policy." in prompt["text"] and "Use fewer layers." not in prompt["text"]
            assert (steer["session"], steer["text"]) == (job.thread_id, "Use fewer layers.")
            assert steer["meta"] == {"steering": {"idleBehavior": "promptRequired"}}
            assert arena.events("cancel") == []
            assert [item.subagent for item in arena.jobs()] == ["developer", "evaluator"]

    _run(scenario())


def test_a_message_steers_only_the_run_of_its_own_experiment(tmp_path: Path) -> None:
    """Two experiments share one agent process, and a message reaches the session of its own run only."""

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            first_id, first = await arena.develop()
            second_id = arena.create_experiment("second", parent_id=first_id)
            _, second = await arena.experiments.move(second_id, DEVELOP, message="Build another policy.")
            assert second is not None
            await arena.turn_started(2)

            await arena.send("service", second_id, "Only for the second.", "m-1")

            await _until(lambda: arena.job_status(second.run_id) is DONE, "the second run to end")
            (steer,) = arena.events("steer")
            assert steer["session"] == arena.subagents.get_job(second.run_id).thread_id
            assert steer["session"] != arena.subagents.get_job(first.run_id).thread_id
            # Each run has its own agent process, and the message started no other.
            assert arena.job_status(first.run_id) is RUNNING and len(arena.events("start")) == 2
            assert arena.user_messages(first_id) == ["Build the policy."]

    _run(scenario())


## B. THE AGENT DOES NOT ADVERTISE STEERING


@pytest.mark.parametrize("entry", ["service", "rest"])
def test_a_message_is_only_logged_when_the_agent_does_not_advertise_steering(tmp_path: Path, entry: str) -> None:
    """Nothing is sent and no notice appears; the run is stopped, and the next run reads the message."""

    async def scenario() -> None:
        async with _arena(tmp_path, "--no-steering") as arena:
            experiment_id, run = await arena.develop()
            assert not arena.steerable(experiment_id)

            stored = await arena.send(entry, experiment_id, "Use fewer layers.", "note-1")

            assert stored["id"] == "note-1"
            assert arena.user_messages(experiment_id) == ["Build the policy.", "Use fewer layers."]
            assert arena.arena_notices(experiment_id) == []
            assert arena.events("steer") == [] and arena.job_status(run.run_id) is RUNNING

            await arena.subagents.stop_run(run.run_id)

            await _until(lambda: arena.experiments.get(experiment_id).block is not None, "the stopped run to block")
            await _until(lambda: arena.events("cancel"), "the agent to see the cancellation")
            assert arena.job_status(run.run_id) is SubagentJobStatus.CANCELLED
            assert arena.events("steer") == []
            assert [message.id for message in arena.conversation(experiment_id)].count("note-1") == 1

            await arena.experiments.move(experiment_id, DEVELOP)

            await arena.turn_started(2)
            assert "Use fewer layers." in arena.events("prompt")[1]["text"]
            assert arena.events("steer") == []

    _run(scenario())


def test_stopping_a_turn_ends_it_as_cancelled(tmp_path: Path) -> None:
    """The agent answers session/cancel by ending its turn as cancelled, which the backend reports as cancelled."""

    async def scenario() -> None:
        async with _arena(tmp_path, "--no-steering") as arena:
            thread = await arena.developer.new()
            turn = asyncio.create_task(arena.developer.prompt(thread, "Work."))
            await arena.turn_started()

            await arena.developer.stop(thread)

            result = await asyncio.wait_for(turn, _DEADLINE_SECONDS)
            assert (result.thread_id, result.state) == (thread, "cancelled")
            assert [event["stop_reason"] for event in arena.events("turn-end")] == ["cancelled"]
            assert len(arena.events("cancel")) == 1 and arena.events("steer") == []

    _run(scenario())


## C. A MESSAGE AFTER THE RUN ENDED


def test_a_message_after_the_run_was_stopped_is_only_logged(tmp_path: Path) -> None:
    """A blocked experiment has no run, so the idle agent is asked nothing and no notice appears."""

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            experiment_id, run = await arena.develop()
            await arena.subagents.stop_run(run.run_id)
            await _until(lambda: arena.experiments.get(experiment_id).block is not None, "the stopped run to block")

            stored = await arena.send("rest", experiment_id, "Too late.", "late-1")

            assert stored["content"] == "Too late."
            assert "Too late." in arena.user_messages(experiment_id)
            assert arena.steering_notices(experiment_id) == [] and arena.events("steer") == []

    _run(scenario())


def test_a_message_for_a_run_that_ended_before_its_completion_was_handled_is_not_steered(tmp_path: Path) -> None:
    """The run has ended but still is the experiment's current run, as before a restart's startup scan."""

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            experiment_id, run = await arena.develop()
            arena.experiments.stop_progression()
            arena.release.touch()
            await _until(lambda: arena.job_status(run.run_id) is DONE, "the run to end")
            assert arena.experiments.get(experiment_id).current_run_id == run.run_id

            await arena.send("service", experiment_id, "Too late.", "late-1")

            assert "Too late." in arena.user_messages(experiment_id)
            assert arena.steering_notices(experiment_id) == [] and arena.events("steer") == []

    _run(scenario())


def test_a_message_while_the_next_stage_runs_never_reaches_the_earlier_agent(tmp_path: Path) -> None:
    """The evaluation takes no steering, and neither it nor the developer's idle agent is sent anything."""

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            experiment_id, run = await arena.develop()
            await arena.send("service", experiment_id, "Wrap it up.", "m-1")
            await _until(lambda: arena.experiments.get(experiment_id).status is EVALUATE, "Evaluate to start")
            (evaluation,) = arena.jobs("evaluator")
            await _until(lambda: arena.job_status(evaluation.run_id) is RUNNING, "the evaluation to run")

            await arena.send("service", experiment_id, "Now be strict.", "m-2")
            late = await arena.subagents.steer_run(run.run_id, "Meant for the developer.")

            assert [event["text"] for event in arena.events("steer")] == ["Wrap it up."]
            assert late.status is SteeringStatus.NOT_DELIVERED
            assert arena.steering_notices(experiment_id) == []
            assert arena.job_status(evaluation.run_id) is RUNNING
            assert "Now be strict." in arena.user_messages(experiment_id)

    _run(scenario())


## D. SEVERAL MESSAGES


@pytest.mark.parametrize("entry", ["service", "rest"])
def test_messages_reach_the_agent_in_the_order_they_were_sent(tmp_path: Path, entry: str) -> None:
    """Each message is delivered while the turn stays open, and the turn reports them in order."""
    texts = ["First: use fewer layers.", "Second: keep the API.", "Third: add tests."]

    async def scenario() -> None:
        async with _arena(tmp_path, "--finish-after", str(len(texts))) as arena:
            experiment_id, run = await arena.develop()

            for index, text in enumerate(texts):
                await arena.send(entry, experiment_id, text, f"m-{index}")
                if index < len(texts) - 1:
                    assert arena.events("turn-end") == [] and arena.job_status(run.run_id) is RUNNING

            await _until(lambda: arena.experiments.get(experiment_id).status is EVALUATE, "Evaluate to start")
            report = ["The turn is finished.", *(f"Steered with: {text}" for text in texts)]
            assert [event["text"] for event in arena.events("steer")] == texts
            assert (arena.subagents.get_job(run.run_id).response or "").splitlines() == report
            assert arena.user_messages(experiment_id) == ["Build the policy.", *texts]
            assert arena.arena_notices(experiment_id) == []

    _run(scenario())


def test_messages_sent_at_the_same_time_are_delivered_in_the_order_they_started(tmp_path: Path) -> None:
    """Concurrent requests are not reordered on their way to the agent."""
    texts = [f"Message {index}." for index in range(8)]

    async def scenario() -> None:
        async with _arena(tmp_path, "--finish-after", str(len(texts))) as arena:
            experiment_id, _ = await arena.develop()

            await asyncio.gather(*(
                arena.send("service", experiment_id, text, f"m-{index}") for index, text in enumerate(texts)
            ))

            await _until(lambda: arena.experiments.get(experiment_id).status is EVALUATE, "Evaluate to start")
            assert [event["text"] for event in arena.events("steer")] == texts

    _run(scenario())


## E. THE ADAPTER DOES NOT TAKE THE MESSAGE


@pytest.mark.parametrize(
    ("outcome", "fragments"),
    [
        ("promptRequired", ("was not delivered", "no running turn", "reads it from this conversation")),
        ("failed", ("was not delivered", "could not apply")),
        ("invalid", ("was not delivered", "rejected the message")),
        ("surprise", ("may not have reached", "did not send it again", "does not recognize")),
        ("startedNewTurn", ("turn that Arena does not track", "no more live messages")),
        ("hang", ("may not have reached", "did not send it again", "did not answer in time")),
        # Whether an internal error leaves delivery unconfirmed is for Arena to decide; the user is told either way.
        ("internal", ()),
        # An agent that advertises steering and then lacks the method is treated as one that cannot be steered.
        ("unknown-method", None),
    ],
)
def test_a_message_the_adapter_does_not_take_is_explained_and_the_run_is_unaffected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, fragments: tuple[str, ...] | None,
) -> None:
    """Arena's notice says what happened, the message is never sent twice, and the run still ends normally."""
    if outcome == "hang":
        monkeypatch.setattr(acp_backend, "_STEERING_TIMEOUT_SECONDS", 0.3)

    async def scenario() -> None:
        async with _arena(tmp_path, "--steer-outcome", outcome) as arena:
            experiment_id, run = await arena.develop()

            await arena.send("service", experiment_id, "Use fewer layers.", "m-1")
            await arena.send("service", experiment_id, "Use fewer layers.", "m-1")  # A retry.

            notices = arena.arena_notices(experiment_id)
            if fragments is None:
                assert notices == []
            else:
                (notice,) = notices
                assert notice.id == "steering:m-1"
                assert all(fragment in notice.content for fragment in fragments), notice.content
            assert arena.user_messages(experiment_id) == ["Build the policy.", "Use fewer layers."]
            assert len(arena.events("steer")) == 1
            assert arena.job_status(run.run_id) is RUNNING
            assert arena.events("turn-end") == [] and arena.events("cancel") == []

            arena.release.touch()

            await _until(lambda: arena.job_status(run.run_id) is DONE, "the run to end")
            assert len(arena.events("prompt")) == 1 and len(arena.jobs("developer")) == 1

    _run(scenario())


def test_a_backend_that_fails_while_steering_is_reported_as_unconfirmed_and_the_request_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unexpected failure inside the backend is explained to the user and leaves the run alone."""

    async def broken(self: ACPSubagentBackend, thread_id: str, text: str) -> SteeringResult:
        raise RuntimeError("The backend broke.")

    monkeypatch.setattr(ACPSubagentBackend, "steer", broken)

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            experiment_id, run = await arena.develop()

            stored = await arena.send("rest", experiment_id, "Use fewer layers.", "m-1")

            assert stored["id"] == "m-1"
            (notice,) = arena.steering_notices(experiment_id)
            assert "may not have reached" in notice.content and "The steering request failed." in notice.content
            assert "The backend broke." not in notice.content  # The error is logged, never put in the conversation.
            assert arena.job_status(run.run_id) is RUNNING and arena.events("steer") == []

    _run(scenario())


def test_a_lost_connection_leaves_the_delivery_unconfirmed_and_steering_returns_with_the_next_process(
    tmp_path: Path,
) -> None:
    """The agent dies on a message: it is neither resent nor lost, and a new process advertises steering again."""

    async def scenario() -> None:
        async with _arena(tmp_path, "--steer-outcome", "crash-once") as arena:
            experiment_id, run = await arena.develop()

            await arena.send("service", experiment_id, "Use fewer layers.", "m-1")

            await _until(lambda: arena.experiments.get(experiment_id).block is not None, "the lost run to block")
            (notice,) = arena.steering_notices(experiment_id)
            assert notice.id == "steering:m-1" and "may not have reached" in notice.content
            assert arena.job_status(run.run_id) is SubagentJobStatus.FAIL
            assert not arena.steerable(experiment_id)
            assert len(arena.events("steer")) == 1

            await arena.send("service", experiment_id, "While nothing runs.", "m-2")
            assert len(arena.steering_notices(experiment_id)) == 1 and len(arena.events("steer")) == 1

            await arena.experiments.move(experiment_id, DEVELOP)
            await arena.turn_started(2)

            first_process, second_process = (event["pid"] for event in arena.events("start"))
            assert first_process != second_process and arena.steerable(experiment_id)
            second_prompt = arena.events("prompt")[1]["text"]
            assert "Use fewer layers." in second_prompt and "While nothing runs." in second_prompt
            await arena.send("service", experiment_id, "Second try.", "m-3")
            await _until(lambda: arena.experiments.get(experiment_id).status is EVALUATE, "Evaluate to start")
            assert [event["text"] for event in arena.events("steer")] == ["Use fewer layers.", "Second try."]

    _run(scenario())


## F. A MESSAGE BEFORE THE TURN STARTS


def test_a_message_sent_while_the_run_starts_is_only_logged_and_not_added_to_its_prompt(tmp_path: Path) -> None:
    """Without a session there is nothing to steer: nothing is sent, and the run's saved inputs are left alone."""

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            experiment_id = arena.create_experiment()
            _, run = await arena.experiments.move(experiment_id, DEVELOP, message="Build the policy.")
            assert run is not None and arena.job_status(run.run_id) is SubagentJobStatus.PENDING

            await arena.send("service", experiment_id, "Hurry up.", "early-1")

            assert arena.steering_notices(experiment_id) == []
            await arena.turn_started()
            assert "Hurry up." not in arena.events("prompt")[0]["text"] and arena.events("steer") == []
            assert "Hurry up." in arena.user_messages(experiment_id)

    _run(scenario())


## G. A MESSAGE WHILE THE RUN IS BEING REPLACED OR STOPPED


def test_a_message_sent_while_a_move_replaces_the_run_is_not_steered_into_the_new_run(tmp_path: Path) -> None:
    """The message arrived during the first run; the run that the move starts reads it from its history instead."""

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            experiment_id, _ = await arena.develop()
            move = asyncio.create_task(arena.experiments.move(experiment_id, DEVELOP, message="Start over."))
            await asyncio.sleep(0)  # The move holds the experiment's lock now, while it stops the first run.
            send = asyncio.create_task(
                arena.experiments.send_message(experiment_id, "Use fewer layers.", message_id="m-1")
            )

            await asyncio.gather(move, send)

            await arena.turn_started(2)
            assert arena.events("steer") == [] and arena.steering_notices(experiment_id) == []
            assert "Use fewer layers." in arena.events("prompt")[1]["text"]

    _run(scenario())


def test_a_message_sent_while_the_run_is_being_stopped_is_not_sent_after_the_cancellation(tmp_path: Path) -> None:
    """The stop is under way, so the agent is not asked to take a message after it was told to cancel."""

    async def scenario() -> None:
        async with _arena(tmp_path) as arena:
            experiment_id, run = await arena.develop()
            stop = asyncio.create_task(arena.subagents.stop_run(run.run_id))
            await asyncio.sleep(0)  # The backend has noted the stop and is sending the cancellation.

            await arena.send("service", experiment_id, "Use fewer layers.", "m-1")

            await stop
            (notice,) = arena.steering_notices(experiment_id)
            assert "was not delivered" in notice.content and "being stopped" in notice.content
            assert arena.events("steer") == [] and len(arena.events("cancel")) == 1
            assert "Use fewer layers." in arena.user_messages(experiment_id)

    _run(scenario())


def test_an_agent_that_ignores_the_request_not_to_start_a_turn_is_not_steered_again(tmp_path: Path) -> None:
    """An adapter that starts a turn of its own breaks the steering contract; it gets no more messages."""

    async def scenario() -> None:
        async with _arena(tmp_path, "--steer-outcome", "startedNewTurn") as arena:
            experiment_id, run = await arena.develop()

            await arena.send("service", experiment_id, "First.", "m-1")
            await arena.send("service", experiment_id, "Second.", "m-2")

            assert not arena.steerable(experiment_id)
            assert [event["text"] for event in arena.events("steer")] == ["First."]
            (notice,) = arena.steering_notices(experiment_id)
            assert notice.id == "steering:m-1"
            assert arena.user_messages(experiment_id) == ["Build the policy.", "First.", "Second."]
            assert arena.job_status(run.run_id) is RUNNING

    _run(scenario())


## H. THE JUDGE


def test_a_message_during_the_judge_review_is_steered_like_any_other_acp_run(tmp_path: Path) -> None:
    """Steering does not look at the stage: the judge's isolated, read-only session takes live messages too.

    Change this test together with a stage option if judge runs should stop taking live messages.
    """

    async def scenario() -> None:
        async with _arena(tmp_path, judge=True) as arena:
            experiment_id = await arena.reach_judge()

            await arena.send("service", experiment_id, "Mind the service level.", "m-1")

            assert "Mind the service level." in arena.user_messages(experiment_id)
            (steer,) = arena.events("steer", log=arena.judge_log)
            assert steer["text"] == "Mind the service level."
            assert arena.steering_notices(experiment_id) == []

    _run(scenario())
