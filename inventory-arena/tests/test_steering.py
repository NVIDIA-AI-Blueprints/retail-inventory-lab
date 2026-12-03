# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live steering: ACP capability gating and outcomes, and the experiment message flow.

The services' behavior against real agent processes is tested in ``test_steering_integration.py``.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from acp.exceptions import RequestError
from acp.schema import AgentCapabilities, InitializeResponse

from inventory_arena.config import ACPSubagentConfig
from inventory_arena.helpers import MAX_CONVERSATION_CHARS, TRUNCATION_MARKER
from inventory_arena.services.experiments import ExperimentStatus
from inventory_arena.services.subagents.backends import ACPSubagentBackend
from inventory_arena.services.subagents.backends.acp import backend as acp_backend
from inventory_arena.services.subagents.backends.acp.backend import _Adapter
from inventory_arena.services.subagents.models import SteeringResult, SteeringStatus
from pipeline_test_utils import FakeSubagents, build_service

_THREAD = "session-1"
_SUPPORTED = {"steering": {"supported": True}}
_HANG = object()


class _NoProcess:
    """The process of a connection double: there is nothing to stop."""

    async def __aexit__(self, *args: object) -> None:
        return None


class _SteeringConnection:
    """Connection double that records extension requests, then answers, raises, or never answers."""

    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def ext_method(self, method: str, params: dict[str, Any]) -> Any:
        """Record the request and play the configured response."""
        self.calls.append((method, params))
        if self.response is _HANG:
            await asyncio.Event().wait()
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


def _backend(
    response: object, *, meta: dict[str, Any] | None, active: bool = True,
) -> tuple[ACPSubagentBackend, _SteeringConnection]:
    """Return a backend whose test thread runs in a process that advertised ``meta``, with a running turn."""
    backend = ACPSubagentBackend(
        name="developer", config=ACPSubagentConfig(type="acp", command="agent"), description="Developer",
    )
    connection = _SteeringConnection(response)
    _attach(backend, connection, meta)
    if active:
        backend._active_threads.add(_THREAD)
    return backend, connection


def _attach(backend: ACPSubagentBackend, connection: _SteeringConnection, meta: dict[str, Any] | None) -> None:
    """Give the test thread its own agent process, which answers through ``connection`` and advertised ``meta``."""
    backend._adapters[_THREAD] = _Adapter(
        process_context=_NoProcess(),  # type: ignore[arg-type]
        conn=connection,  # type: ignore[arg-type]
        init_response=InitializeResponse(protocol_version=1, agent_capabilities=AgentCapabilities(), field_meta=meta),
    )


## THE ACP BACKEND


def test_steering_sends_the_extension_with_prompt_required_idle_behavior() -> None:
    """The request is the documented one, with the opt-in that stops an idle agent from starting a turn."""
    backend, connection = _backend({"outcome": "injected"}, meta=_SUPPORTED)

    result = asyncio.run(backend.steer(_THREAD, "Keep the API."))

    assert result.status is SteeringStatus.INJECTED
    assert connection.calls == [(
        "session/steering",
        {
            "sessionId": _THREAD,
            "prompt": [{"type": "text", "text": "Keep the API."}],
            "_meta": {"steering": {"idleBehavior": "promptRequired"}},
        },
    )]


@pytest.mark.parametrize(
    "meta",
    [
        None,
        {},
        {"steering": {}},
        {"steering": {"supported": False}},
        {"steering": {"supported": "yes"}},
        {"steering": {"supported": 1}},
        {"steering": True},
    ],
)
def test_steering_requires_the_advertised_capability(meta: dict[str, Any] | None) -> None:
    """Only a true flag at ``_meta.steering.supported`` enables steering, and nothing is sent without it."""
    backend, connection = _backend({"outcome": "injected"}, meta=meta)

    result = asyncio.run(backend.steer(_THREAD, "Hi"))

    assert result.status is SteeringStatus.UNSUPPORTED and connection.calls == []


def test_steering_is_lost_with_the_connection() -> None:
    """A closed connection takes its capabilities with it."""
    backend, _connection = _backend({"outcome": "injected"}, meta=_SUPPORTED)
    asyncio.run(backend.close())

    assert asyncio.run(backend.steer(_THREAD, "Hi")).status is SteeringStatus.UNSUPPORTED


def test_steering_an_idle_thread_sends_nothing() -> None:
    """Without a running turn there is nothing to steer."""
    backend, connection = _backend({"outcome": "injected"}, meta=_SUPPORTED, active=False)

    assert asyncio.run(backend.steer(_THREAD, "Hi")).status is SteeringStatus.NOT_DELIVERED
    assert connection.calls == []


def test_steering_a_thread_that_is_being_stopped_sends_nothing() -> None:
    """A message is not sent after the agent was told to cancel its turn."""
    backend, connection = _backend({"outcome": "injected"}, meta=_SUPPORTED)
    backend._stop_requested.add(_THREAD)

    result = asyncio.run(backend.steer(_THREAD, "Hi"))

    assert result.status is SteeringStatus.NOT_DELIVERED and "stopped" in result.detail
    assert connection.calls == []


@pytest.mark.parametrize(
    ("response", "status"),
    [
        ({"outcome": "promptRequired", "reason": "noRunningTurn"}, SteeringStatus.NOT_DELIVERED),
        ({"outcome": "failed"}, SteeringStatus.NOT_DELIVERED),
        ({"outcome": "startedNewTurn"}, SteeringStatus.PROTOCOL_MISMATCH),
        ({"outcome": "surprise"}, SteeringStatus.UNCONFIRMED),
        ({}, SteeringStatus.UNCONFIRMED),
        (None, SteeringStatus.UNCONFIRMED),
        ("injected", SteeringStatus.UNCONFIRMED),
        (["injected"], SteeringStatus.UNCONFIRMED),
        (RequestError.method_not_found("_session/steering"), SteeringStatus.UNSUPPORTED),
        (RequestError.invalid_params(), SteeringStatus.NOT_DELIVERED),
        (RequestError.internal_error(), SteeringStatus.NOT_DELIVERED),
        (TimeoutError(), SteeringStatus.UNCONFIRMED),
        (ConnectionError(), SteeringStatus.UNCONFIRMED),
        (BrokenPipeError(), SteeringStatus.UNCONFIRMED),
    ],
)
def test_steering_outcomes(response: object, status: SteeringStatus) -> None:
    """Each answer of the adapter, and each failure to get one, maps to one status, and nothing is resent."""
    backend, connection = _backend(response, meta=_SUPPORTED)

    assert asyncio.run(backend.steer(_THREAD, "Hi")).status is status
    assert len(connection.calls) == 1


def test_a_request_that_gets_no_answer_is_unconfirmed_after_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent that never answers does not hold the caller beyond the timeout, and the message is not resent."""
    monkeypatch.setattr(acp_backend, "_STEERING_TIMEOUT_SECONDS", 0.05)
    backend, connection = _backend(_HANG, meta=_SUPPORTED)

    # Without the timeout the request would wait forever, so the test bounds it and fails instead of hanging.
    result = asyncio.run(asyncio.wait_for(backend.steer(_THREAD, "Hi"), 5))

    assert result.status is SteeringStatus.UNCONFIRMED and len(connection.calls) == 1


def test_a_cancelled_steering_request_propagates_the_cancellation() -> None:
    """A caller that is cancelled while steering is cancelled, not told that the delivery failed."""
    backend, _connection = _backend(asyncio.CancelledError(), meta=_SUPPORTED)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(backend.steer(_THREAD, "Hi"))


@pytest.mark.parametrize(
    "response",
    [
        RequestError(-32602, "secret message", {"path": "/home/secret/project", "reason": "secret"}),
        RequestError(-32603, "secret traceback"),
        {"outcome": "failed", "reason": "secret reason"},
        {"outcome": "secret outcome"},
    ],
)
def test_what_the_adapter_says_never_reaches_the_details(response: object) -> None:
    """Details end up in the public conversation, so they are fixed sentences and never adapter text."""
    backend, _connection = _backend(response, meta=_SUPPORTED)

    result = asyncio.run(backend.steer(_THREAD, "Hi"))

    assert result.detail and "secret" not in result.detail


def test_an_agent_that_starts_a_turn_of_its_own_is_not_steered_again_by_that_process() -> None:
    """``startedNewTurn`` proves that the agent ignored the idle opt-in, so it is trusted with no more messages."""
    backend, connection = _backend({"outcome": "startedNewTurn"}, meta=_SUPPORTED)

    first = asyncio.run(backend.steer(_THREAD, "First."))
    second = asyncio.run(backend.steer(_THREAD, "Second."))

    assert (first.status, second.status) == (SteeringStatus.PROTOCOL_MISMATCH, SteeringStatus.UNSUPPORTED)
    assert not backend.supports_steering(_THREAD) and len(connection.calls) == 1
    asyncio.run(backend.close())
    # The thread's next process, which the next run starts, begins with a clean slate.
    _attach(backend, connection, _SUPPORTED)
    assert backend.supports_steering(_THREAD)


## A REAL AGENT PROCESS


def _live_backend(tmp_path: Path, *args: str) -> ACPSubagentBackend:
    """Return a backend for the fake agent process, which logs what it does to ``agent.jsonl`` in ``tmp_path``."""
    agent = Path(__file__).with_name("steering_agent.py")
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(
            type="acp", command=sys.executable, args=[str(agent), "--log", str(tmp_path / "agent.jsonl"), *args],
        ),
        description="Developer",
    )
    backend.set_workspace_root(tmp_path)
    return backend


def _agent_events(tmp_path: Path, kind: str) -> list[dict[str, Any]]:
    """Return what the fake agent process logged so far, of one kind."""
    try:
        text = (tmp_path / "agent.jsonl").read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    # A line is complete once its newline is there.
    return [event for event in map(json.loads, text.split("\n")[:-1]) if event["event"] == kind]


async def _turn_running(tmp_path: Path) -> None:
    """Wait until the agent logged that its prompt runs, which is when it can be steered."""
    async with asyncio.timeout(10):
        while not _agent_events(tmp_path, "prompt"):
            await asyncio.sleep(0.01)


def test_steering_a_real_acp_process_ends_its_running_turn(tmp_path: Path) -> None:
    """Over a real stdio connection a steer reaches the running prompt, and none is sent once the turn ended."""

    async def run_test() -> None:
        backend = _live_backend(tmp_path)
        try:
            thread = await backend.new()
            assert backend.supports_steering(thread)
            turn = asyncio.create_task(backend.prompt(thread, "work"))
            await _turn_running(tmp_path)

            assert (await backend.steer(thread, "Change course.")).status is SteeringStatus.INJECTED

            assert (await asyncio.wait_for(turn, 10)).state == "completed"
            assert (await backend.steer(thread, "Too late.")).status is SteeringStatus.NOT_DELIVERED
            assert [event["text"] for event in _agent_events(tmp_path, "steer")] == ["Change course."]
        finally:
            await backend.close()

    asyncio.run(run_test())


def test_a_real_acp_process_without_the_flag_is_not_steered(tmp_path: Path) -> None:
    """An agent that does not advertise steering is sent nothing."""

    async def run_test() -> None:
        backend = _live_backend(tmp_path, "--no-steering")
        try:
            thread = await backend.new()
            assert not backend.supports_steering(thread)
            assert (await backend.steer(thread, "Hi")).status is SteeringStatus.UNSUPPORTED
            assert _agent_events(tmp_path, "steer") == []
        finally:
            await backend.close()

    asyncio.run(run_test())


## THE EXPERIMENT SERVICE


def _draft(tmp_path: Path, result: SteeringResult) -> tuple[FakeSubagents, Any, str]:
    """Return an experiment service over fake subagents that answer every steer with ``result``; it has no run."""
    subagents = FakeSubagents(tmp_path)
    subagents.steering = result
    service = build_service(tmp_path, subagents)
    experiment_id = service.create(name="Steer", slug="steer").id
    return subagents, service, experiment_id


def _develop(tmp_path: Path, result: SteeringResult) -> tuple[FakeSubagents, Any, str]:
    """Return the same, with the experiment in Develop and its developer run current."""
    subagents, service, experiment_id = _draft(tmp_path, result)
    asyncio.run(service.move(experiment_id, ExperimentStatus.DEVELOP))
    return subagents, service, experiment_id


def _notices(service: Any, experiment_id: str) -> list[Any]:
    """Return the steering notices of an experiment."""
    return [m for m in service.get_messages(experiment_id) if m.id.startswith("steering:")]


def test_message_steers_the_current_run_and_stays_in_the_conversation(tmp_path: Path) -> None:
    """An accepted message is steered into the current run, saved once, and not explained."""
    subagents, service, experiment_id = _develop(tmp_path, SteeringResult(SteeringStatus.INJECTED))
    run_id = service.get(experiment_id).current_run_id

    message = asyncio.run(service.send_message(experiment_id, "Use fewer layers.", message_id="m-1"))

    assert subagents.steered == [(run_id, "Use fewer layers.")]
    assert [m.content for m in service.get_messages(experiment_id) if m.author == "user"][-1] == message.content
    assert _notices(service, experiment_id) == []


def test_repeated_message_id_is_steered_once(tmp_path: Path) -> None:
    """A retry with the same ID returns the saved message and is never sent again."""
    subagents, service, experiment_id = _develop(tmp_path, SteeringResult(SteeringStatus.INJECTED))

    asyncio.run(service.send_message(experiment_id, "Once.", message_id="m-1"))
    asyncio.run(service.send_message(experiment_id, "Once.", message_id="m-1"))

    assert len(subagents.steered) == 1


def test_unsupported_agent_only_logs_the_message(tmp_path: Path) -> None:
    """An agent that cannot be steered gets the message in the conversation, with no notice."""
    _subagents, service, experiment_id = _develop(tmp_path, SteeringResult(SteeringStatus.UNSUPPORTED))
    before = len(service.get_messages(experiment_id))

    asyncio.run(service.send_message(experiment_id, "Hello."))

    assert len(service.get_messages(experiment_id)) == before + 1
    assert _notices(service, experiment_id) == []


def test_message_without_a_run_is_not_steered(tmp_path: Path) -> None:
    """With no run, the message only joins the conversation."""
    subagents, service, experiment_id = _draft(tmp_path, SteeringResult(SteeringStatus.INJECTED))

    asyncio.run(service.send_message(experiment_id, "Hello."))

    assert subagents.steered == []


def test_message_sent_while_a_move_or_block_holds_the_lock_is_only_logged(tmp_path: Path) -> None:
    """The run is being replaced or ended, so its successor reads the message from its history instead."""
    subagents, service, experiment_id = _develop(tmp_path, SteeringResult(SteeringStatus.INJECTED))

    async def scenario() -> None:
        async with service._lock(experiment_id):
            # A send that waited for this lock would never return, because the test holds it.
            async with asyncio.timeout(5):
                await service.send_message(experiment_id, "Hello.")

    asyncio.run(scenario())

    assert subagents.steered == [] and _notices(service, experiment_id) == []
    assert service.get_messages(experiment_id)[-1].content == "Hello."


@pytest.mark.parametrize(
    "status", [SteeringStatus.NOT_DELIVERED, SteeringStatus.UNCONFIRMED, SteeringStatus.PROTOCOL_MISMATCH],
)
def test_failed_delivery_is_explained_by_an_arena_notice(tmp_path: Path, status: SteeringStatus) -> None:
    """The notice is in the third person, names the role, and leaves the run and the experiment alone."""
    subagents, service, experiment_id = _develop(tmp_path, SteeringResult(status, "Because."))
    before = service.get(experiment_id)

    message = asyncio.run(service.send_message(experiment_id, "Hello."))

    (notice,) = _notices(service, experiment_id)
    assert notice.id == f"steering:{message.id}" and notice.author == "arena"
    assert "developer" in notice.content and "Your" not in notice.content and "your" not in notice.content
    assert ("Because." in notice.content) == (status is not SteeringStatus.PROTOCOL_MISMATCH)
    after = service.get(experiment_id)
    assert (after.status, after.current_run_id, after.block) == (before.status, before.current_run_id, before.block)
    assert len(subagents.steered) == 1 and subagents.stopped == []


def test_an_oversized_message_is_steered_within_the_conversation_budget(tmp_path: Path) -> None:
    """The agent gets the first part of a huge message, as its prompt history would; the saved message is whole."""
    subagents, service, experiment_id = _develop(tmp_path, SteeringResult(SteeringStatus.INJECTED))
    content = "x" * (MAX_CONVERSATION_CHARS + 5_000)

    message = asyncio.run(service.send_message(experiment_id, content))

    ((_, steered),) = subagents.steered
    assert len(steered) == MAX_CONVERSATION_CHARS and steered.endswith(TRUNCATION_MARKER)
    assert message.content == content
