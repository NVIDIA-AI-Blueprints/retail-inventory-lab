# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live steering: ACP capability gating and outcomes, and the experiment message flow."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest
from acp.exceptions import RequestError
from acp.schema import AgentCapabilities, InitializeResponse

from inventory_arena.config import ACPSubagentConfig
from inventory_arena.services.experiments import ExperimentStatus
from inventory_arena.services.subagents.backends import ACPSubagentBackend, SteeringResult, SteeringStatus
from pipeline_test_utils import FakeSubagents, build_service

_THREAD = "session-1"


class _SteeringConnection:
    """Connection double that records extension requests."""

    def __init__(self, response: dict[str, Any] | Exception) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((method, params))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _backend(
    response: dict[str, Any] | Exception, *, meta: dict[str, Any] | None, active: bool = True,
) -> tuple[ACPSubagentBackend, _SteeringConnection]:
    backend = ACPSubagentBackend(
        name="developer", config=ACPSubagentConfig(type="acp", command="agent"), description="Developer",
    )
    connection = _SteeringConnection(response)
    backend._conn = connection  # type: ignore[assignment]
    backend._init_response = InitializeResponse(
        protocol_version=1, agent_capabilities=AgentCapabilities(), field_meta=meta,
    )
    if active:
        backend._active_threads.add(_THREAD)
    return backend, connection


_SUPPORTED = {"steering": {"supported": True}}


def test_steering_sends_the_extension_with_prompt_required_idle_behavior() -> None:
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


@pytest.mark.parametrize("meta", [None, {}, {"steering": {}}, {"steering": {"supported": False}}])
def test_steering_requires_the_advertised_capability(meta: dict[str, Any] | None) -> None:
    backend, connection = _backend({"outcome": "injected"}, meta=meta)

    result = asyncio.run(backend.steer(_THREAD, "Hi"))

    assert result.status is SteeringStatus.UNSUPPORTED and connection.calls == []


def test_steering_is_lost_with_the_connection() -> None:
    backend, _connection = _backend({"outcome": "injected"}, meta=_SUPPORTED)
    asyncio.run(backend.close())

    assert asyncio.run(backend.steer(_THREAD, "Hi")).status is SteeringStatus.UNSUPPORTED


def test_steering_an_idle_thread_sends_nothing() -> None:
    backend, connection = _backend({"outcome": "injected"}, meta=_SUPPORTED, active=False)

    assert asyncio.run(backend.steer(_THREAD, "Hi")).status is SteeringStatus.NOT_DELIVERED
    assert connection.calls == []


@pytest.mark.parametrize(
    ("response", "status"),
    [
        ({"outcome": "promptRequired", "reason": "noRunningTurn"}, SteeringStatus.NOT_DELIVERED),
        ({"outcome": "failed"}, SteeringStatus.NOT_DELIVERED),
        ({"outcome": "startedNewTurn"}, SteeringStatus.PROTOCOL_MISMATCH),
        ({"outcome": "surprise"}, SteeringStatus.UNCONFIRMED),
        (RequestError.method_not_found("_session/steering"), SteeringStatus.UNSUPPORTED),
        (RequestError.invalid_params(), SteeringStatus.NOT_DELIVERED),
        (TimeoutError(), SteeringStatus.UNCONFIRMED),
        (ConnectionError(), SteeringStatus.UNCONFIRMED),
    ],
)
def test_steering_outcomes(response: dict[str, Any] | Exception, status: SteeringStatus) -> None:
    backend, connection = _backend(response, meta=_SUPPORTED)

    assert asyncio.run(backend.steer(_THREAD, "Hi")).status is status
    assert len(connection.calls) == 1  # Never resent automatically.


def _running(tmp_path: Path, result: SteeringResult) -> tuple[FakeSubagents, Any, str]:
    subagents = FakeSubagents(tmp_path)
    subagents.steering = result
    service = build_service(tmp_path, subagents)
    experiment_id = service.create(name="Steer", slug="steer").id
    return subagents, service, experiment_id


def _develop(tmp_path: Path, result: SteeringResult) -> tuple[FakeSubagents, Any, str]:
    subagents, service, experiment_id = _running(tmp_path, result)
    asyncio.run(service.move(experiment_id, ExperimentStatus.DEVELOP))
    return subagents, service, experiment_id


def test_message_steers_the_current_run_and_stays_in_the_conversation(tmp_path: Path) -> None:
    subagents, service, experiment_id = _develop(tmp_path, SteeringResult(SteeringStatus.INJECTED))
    run_id = service.get(experiment_id).current_run_id

    message = asyncio.run(service.send_message(experiment_id, "Use fewer layers.", message_id="m-1"))

    assert subagents.steered == [(run_id, "Use fewer layers.")]
    assert [m.content for m in service.get_messages(experiment_id) if m.author != "arena"][-1] == message.content
    assert not [m for m in service.get_messages(experiment_id) if m.id.startswith("steering:")]


def test_repeated_message_id_is_steered_once(tmp_path: Path) -> None:
    subagents, service, experiment_id = _develop(tmp_path, SteeringResult(SteeringStatus.INJECTED))

    asyncio.run(service.send_message(experiment_id, "Once.", message_id="m-1"))
    asyncio.run(service.send_message(experiment_id, "Once.", message_id="m-1"))

    assert len(subagents.steered) == 1


def test_unsupported_agent_only_logs_the_message(tmp_path: Path) -> None:
    _subagents, service, experiment_id = _develop(tmp_path, SteeringResult(SteeringStatus.UNSUPPORTED))
    before = len(service.get_messages(experiment_id))

    asyncio.run(service.send_message(experiment_id, "Hello."))

    assert len(service.get_messages(experiment_id)) == before + 1


def test_message_without_a_run_is_not_steered(tmp_path: Path) -> None:
    subagents, service, experiment_id = _running(tmp_path, SteeringResult(SteeringStatus.INJECTED))

    asyncio.run(service.send_message(experiment_id, "Hello."))

    assert subagents.steered == []


@pytest.mark.parametrize("status", [SteeringStatus.NOT_DELIVERED, SteeringStatus.UNCONFIRMED])
def test_failed_delivery_is_explained_by_an_arena_notice(tmp_path: Path, status: SteeringStatus) -> None:
    subagents, service, experiment_id = _develop(tmp_path, SteeringResult(status, "Because."))

    message = asyncio.run(service.send_message(experiment_id, "Hello."))

    notices = [m for m in service.get_messages(experiment_id) if m.author == "arena"]
    assert notices[-1].id == f"steering:{message.id}" and "Because." in notices[-1].content
    assert len(subagents.steered) == 1


def _live_backend(*args: str) -> ACPSubagentBackend:
    agent = Path(__file__).with_name("steering_agent.py")
    return ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command=sys.executable, args=[str(agent), *args]),
        description="Developer",
    )


def test_steering_a_real_acp_process_ends_its_running_turn() -> None:
    """Over a real stdio connection, a steer reaches the running prompt, and a late one is refused."""

    async def run_test() -> None:
        backend = _live_backend()
        try:
            thread = await backend.new()
            assert backend.supports_steering()
            turn = asyncio.create_task(backend.prompt(thread, "work"))
            await asyncio.sleep(0.5)  # Let the agent's prompt start.
            assert (await backend.steer(thread, "Change course.")).status is SteeringStatus.INJECTED
            assert (await asyncio.wait_for(turn, 10)).state == "completed"
            assert (await backend.steer(thread, "Too late.")).status is SteeringStatus.NOT_DELIVERED
        finally:
            await backend.close()

    asyncio.run(run_test())


def test_a_real_acp_process_without_the_flag_is_not_steered() -> None:
    async def run_test() -> None:
        backend = _live_backend("--no-steering")
        try:
            thread = await backend.new()
            assert not backend.supports_steering()
            assert (await backend.steer(thread, "Hi")).status is SteeringStatus.UNSUPPORTED
        finally:
            await backend.close()

    asyncio.run(run_test())
