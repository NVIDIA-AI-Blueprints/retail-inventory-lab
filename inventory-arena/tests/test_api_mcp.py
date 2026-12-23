# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the manager and judge FastMCP transports."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastmcp import Client

from inventory_arena.cli import project_setup
from inventory_arena.services.api.mcp import build_judge_http_app, build_judge_mcp_server, build_mcp_server
from inventory_arena.services.experiments import ExperimentService, ExperimentStatus
from inventory_arena.services.experiments.operations import ExperimentOperations
from inventory_arena.services.subagents import ARENA_TOKEN_HEADER, ConversationMessage, SubagentJob, SubagentJobStatus
from inventory_arena.services.subagents.errors import SubagentNotConnectedError
from pipeline_test_utils import FakeSubagents, build_service, end_run, reach_judge

_MANAGER_TOOLS = {
    "list_experiments",
    "list_experiment_metrics",
    "get_experiment",
    "get_experiment_activity",
    "get_experiment_messages",
    "create_experiment",
    "add_experiment_message",
    "update_experiment",
    "delete_experiment",
    "move_experiment",
    "block_experiment",
    "list_subagents",
    "get_subagent_status",
    "get_subagent_job",
    "list_subagent_jobs",
    "list_pending_subagent_permissions",
    "resolve_subagent_permission",
    "stop_subagent",
}
_JUDGE_READ_ONLY_TOOLS = {"get_experiment", "get_experiment_messages", "get_subagent_job", "list_experiment_metrics"}
_JUDGE_ACTION_TOOLS = {"move_experiment", "block_experiment"}
_PROTOCOL_VERSION = "2025-06-18"


def _services() -> tuple[MagicMock, MagicMock]:
    experiments = MagicMock()
    experiments.list_all.return_value = []
    experiments.list_metric_definitions.return_value = []
    subagents = MagicMock()
    subagents.list_jobs.return_value = []
    subagents.list_subagents.return_value = []
    subagents.list_pending_permissions.return_value = []
    subagents.resolve_permission = AsyncMock()
    return experiments, subagents


## MANAGER TOOLS


def test_mcp_lists_stable_tool_surface_tags_and_annotations() -> None:
    """FastMCP publishes one move tool, matching tags and read-only hints, and installed permissions."""
    experiments, subagents = _services()

    async def inspect_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            tools = await client.list_tools()

        assert {item.name for item in tools} == _MANAGER_TOOLS
        tags = {item.name: set(item.meta["fastmcp"]["tags"]) for item in tools}  # type: ignore[index]
        for item in tools:
            assert item.annotations is not None
            assert item.annotations.read_only_hint == (tags[item.name] == {"query"})
        assert set(project_setup._READ_ONLY_ARENA_TOOLS) == {
            item.name for item in tools if item.annotations and item.annotations.read_only_hint
        }
        assert set(project_setup._MUTATING_ARENA_TOOLS) == {
            item.name for item in tools if item.annotations and not item.annotations.read_only_hint
        }
        schemas = {item.name: item.input_schema for item in tools}
        move = schemas["move_experiment"]
        assert set(move["properties"]) == {"experiment_id", "column", "message", "message_id"}
        assert set(move["required"]) == {"experiment_id", "column"}
        assert json.dumps([status.value for status in ExperimentStatus]) in json.dumps(move)
        assert set(schemas["block_experiment"]["required"]) == {"experiment_id", "reason"}

    asyncio.run(inspect_tools())


def test_mcp_and_shared_operation_return_identical_results() -> None:
    """MCP preserves the shared JSON-string operation result."""
    experiments, subagents = _services()
    operations = ExperimentOperations(experiments, subagents)

    async def compare_results() -> None:
        expected = await operations.list_experiments()
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool("list_experiments", {})
        assert result.data == expected
        assert json.loads(result.data) == []

    asyncio.run(compare_results())


def test_mcp_adds_a_message_without_moving_the_experiment() -> None:
    """Managers can persist instructions independently of a board move."""
    experiments, subagents = _services()
    message = ConversationMessage(id="message-1", author="user", content="Try a smaller model.")
    experiments.send_message = AsyncMock(return_value=message)
    experiments.move = AsyncMock()

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "add_experiment_message",
                {"experiment_id": "experiment-1", "content": message.content, "message_id": message.id},
            )
        assert json.loads(result.data) == message.model_dump(mode="json")

    asyncio.run(call_tool())
    experiments.send_message.assert_awaited_once_with("experiment-1", message.content, message_id=message.id)
    experiments.move.assert_not_awaited()


def test_mcp_reads_bounded_conversation_pages() -> None:
    """The read-only tool exposes attributed text and an explicit next offset."""
    experiments, subagents = _services()
    experiments.get_messages.return_value = [ConversationMessage(author="user", content="First.\nSecond.")]

    async def read_pages() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            first = json.loads((await client.call_tool(
                "get_experiment_messages", {"experiment_id": "experiment-1", "limit": 10},
            )).data)
            following = json.loads((await client.call_tool(
                "get_experiment_messages", {"experiment_id": "experiment-1", "offset": first["next_offset"]},
            )).data)
            assert first["text"] + following["text"] == "user:\nFirst.\nSecond."
            assert following["next_offset"] is None
            invalid = await client.call_tool(
                "get_experiment_messages", {"experiment_id": "experiment-1", "limit": 40_001},
                raise_on_error=False,
            )
            assert invalid.is_error

    asyncio.run(read_pages())


def test_mcp_moves_and_blocks_experiments_through_the_service(tmp_path: Path) -> None:
    """The move tool starts the column's subagent; block holds the stage with its reason."""

    async def scenario() -> None:
        subagents = FakeSubagents(tmp_path)
        service = build_service(tmp_path, subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        async with Client(build_mcp_server(service, subagents)) as client:  # type: ignore[arg-type]
            moved = json.loads((await client.call_tool("move_experiment", {
                "experiment_id": experiment.id, "column": "DEVELOP", "message": "Train it.", "message_id": "m-1",
            })).data)
            unknown = await client.call_tool(
                "move_experiment", {"experiment_id": experiment.id, "column": "REVIEW"}, raise_on_error=False,
            )
            judged = await client.call_tool(
                "move_experiment", {"experiment_id": experiment.id, "column": "JUDGE"}, raise_on_error=False,
            )
            blocked = json.loads((await client.call_tool(
                "block_experiment", {"experiment_id": experiment.id, "reason": "Waiting for a GPU."},
            )).data)

        assert moved["experiment"]["status"] == "DEVELOP"
        assert moved["experiment"]["is_running"] is True and "messages" not in moved["experiment"]
        assert moved["job"]["subagent"] == "developer"
        assert moved["experiment"]["current_run_id"] == moved["job"]["run_id"]
        assert "without waiting or polling" in moved["message"]
        assert unknown.is_error
        assert judged.is_error and "requires metrics" in judged.content[0].text
        assert blocked["block"]["reason"] == "Waiting for a GPU." and blocked["is_blocked"] is True

    asyncio.run(scenario())


def test_mcp_reports_jobs_and_flags(tmp_path: Path) -> None:
    """Activity lists every run oldest first; summaries report any live run as running."""

    async def scenario() -> None:
        subagents = FakeSubagents(tmp_path)
        service = build_service(tmp_path, subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        await reach_judge(service, subagents, experiment.id)
        operations = ExperimentOperations(service, subagents)  # type: ignore[arg-type]

        activity = json.loads(await operations.get_experiment_activity(experiment.id))
        listed = json.loads(await operations.list_experiments())

        assert [job["subagent"] for job in activity["jobs"]] == ["developer", "evaluator", "judge"]
        assert "response" not in activity["jobs"][-1]
        assert (listed[0]["is_running"], listed[0]["is_blocked"]) == (True, False)

    asyncio.run(scenario())


def test_mcp_preserves_service_rejection_messages() -> None:
    """Service validation messages remain visible with the MCP error flag."""
    experiments, subagents = _services()
    experiments.create.side_effect = ValueError("invalid slug")

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "create_experiment", {"name": "Invalid", "slug": "../invalid"}, raise_on_error=False,
            )
        assert result.is_error is True
        assert result.content[0].text == "invalid slug"

    asyncio.run(call_tool())


def test_mcp_move_receipt_reports_a_run_that_could_not_start(tmp_path: Path) -> None:
    """A start failure is not a tool error: the receipt states the block and its reason."""

    async def scenario() -> None:
        subagents = FakeSubagents(tmp_path)
        subagents.start_errors["developer"] = SubagentNotConnectedError("npm error package not found")
        service = build_service(tmp_path, subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        async with Client(build_mcp_server(service, subagents)) as client:  # type: ignore[arg-type]
            moved = json.loads((await client.call_tool(
                "move_experiment", {"experiment_id": experiment.id, "column": "DEVELOP"},
            )).data)

        assert (moved["experiment"]["is_blocked"], moved["job"]) == (True, None)
        assert "blocked the experiment in Develop" in moved["message"]
        assert "npm error package not found" in moved["message"]

    asyncio.run(scenario())


def test_mcp_exposes_subagent_permission_decisions_through_arena() -> None:
    """MCP lists pending choices and submits the user's selected option."""
    experiments, subagents = _services()
    permission = MagicMock()
    permission.model_dump.return_value = {"run_id": "run-1", "permission_id": "permission-1"}
    subagents.list_pending_permissions.return_value = [permission]

    async def call_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            listed = await client.call_tool("list_pending_subagent_permissions", {"run_id": "run-1"})
            resolved = await client.call_tool(
                "resolve_subagent_permission",
                {"run_id": "run-1", "permission_id": "permission-1", "option_id": "allow-once"},
            )

        assert json.loads(listed.data) == [permission.model_dump.return_value]
        assert resolved.data == "success"
        subagents.resolve_permission.assert_awaited_once_with("run-1", "permission-1", "allow-once")

    asyncio.run(call_tools())


@pytest.mark.parametrize("tool_name", ["update_experiment", "delete_experiment"])
def test_mcp_acknowledges_existing_experiment_mutations(tool_name: str) -> None:
    """Successful updates return an acknowledgment instead of echoing the record."""
    experiments, subagents = _services()

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(tool_name, {"experiment_id": "experiment-1"})
        assert result.data == "success"

    asyncio.run(call_tool())
    assert getattr(experiments, tool_name.removesuffix("_experiment")).call_count == 1


## JUDGE ENDPOINT


class _JudgeConnection:
    """One MCP session with the judge endpoint, speaking JSON-RPC over HTTP."""

    def __init__(self, client: httpx.AsyncClient, token: str | None) -> None:
        self._client = client
        self._token = token
        self._session_id: str | None = None
        self._request_id = 0

    async def post(self, method: str, params: dict[str, object] | None = None) -> httpx.Response:
        """Send one request, or a notification when the method is a notification."""
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": _PROTOCOL_VERSION,
        }
        if self._token is not None:
            headers[ARENA_TOKEN_HEADER] = self._token
        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id
        body: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not method.startswith("notifications/"):
            self._request_id += 1
            body["id"] = self._request_id
        return await self._client.post("/", headers=headers, json=body)

    async def initialize(self) -> None:
        """Open the session the way an agent does when its MCP server starts."""
        response = await self.post("initialize", {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "test-judge", "version": "1"},
        })
        assert response.status_code == 200, response.text
        self._session_id = response.headers["mcp-session-id"]
        assert (await self.post("notifications/initialized")).status_code == 202

    async def request(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]:
        """Send one request and return its JSON-RPC message."""
        response = await self.post(method, params)
        assert response.status_code == 200, response.text
        return _message(response)

    async def call(self, tool: str, arguments: dict[str, object]) -> tuple[bool, str]:
        """Call a tool and return whether it failed and its text."""
        message = await self.request("tools/call", {"name": tool, "arguments": arguments})
        result = cast(dict[str, object], message["result"])
        content = cast(list[dict[str, str]], result["content"])
        return bool(result.get("isError")), content[0]["text"]


def _message(response: httpx.Response) -> dict[str, object]:
    """Return the JSON-RPC message from a JSON or event-stream response."""
    if response.headers["content-type"].startswith("application/json"):
        return cast(dict[str, object], response.json())
    data = [line.removeprefix("data:").strip() for line in response.text.splitlines() if line.startswith("data:")]
    return cast(dict[str, object], json.loads(data[-1]))


@asynccontextmanager
async def _judge_endpoint(service: ExperimentService, subagents: FakeSubagents) -> AsyncIterator[httpx.AsyncClient]:
    """Serve the judge endpoint behind its credential gate in this event loop."""
    app = build_judge_http_app(build_judge_mcp_server(service, subagents), subagents)  # type: ignore[arg-type]
    async with app.lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:57341") as client:
            yield client


@pytest.mark.parametrize("token", [None, "unregistered-run-token"])
def test_manager_endpoint_ignores_optional_run_credentials(token: str | None) -> None:
    """Sending a run token does not enable authentication on the manager endpoint."""
    experiments, subagents = _services()

    async def scenario() -> None:
        app = build_mcp_server(experiments, subagents).http_app(path="/")
        async with app.lifespan(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:57341") as client:
                connection = _JudgeConnection(client, token)
                await connection.initialize()
                response = await connection.request("tools/list", {})
                tools = cast(dict[str, list[dict[str, object]]], response["result"])["tools"]
                assert {tool["name"] for tool in tools} == _MANAGER_TOOLS
        subagents.resolve_session_token.assert_not_called()

    asyncio.run(scenario())


async def _reviewing(
    tmp_path: Path, *, assistant: bool = False,
) -> tuple[FakeSubagents, ExperimentService, str, SubagentJob]:
    """Advance to a running judge or terminal assistant whose session holds credential ``token``."""
    subagents = FakeSubagents(tmp_path)
    service = build_service(tmp_path, subagents)
    experiment = service.create(name="Policy search", slug="policy-search")
    judge = await reach_judge(service, subagents, experiment.id)
    if assistant:
        await service.move(experiment.id, ExperimentStatus.SUCCESS, message="Approved.", actor_run_id=judge.run_id)
        await end_run(service, judge)
        await service.send_message(experiment.id, "Why does it order early?")
        judge = subagents.latest("assistant")
    subagents.tokens["token"] = judge.run_id
    return subagents, service, experiment.id, judge


@pytest.mark.parametrize("assistant", [False, True])
def test_judge_endpoint_requires_a_live_run_credential(tmp_path: Path, assistant: bool) -> None:
    """Missing, unknown, and revoked credentials get 401; OAuth discovery gets 404."""

    async def scenario() -> None:
        subagents, service, _experiment_id, judge = await _reviewing(tmp_path, assistant=assistant)
        async with _judge_endpoint(service, subagents) as client:
            for credential in (None, "not-a-credential"):
                rejected = await _JudgeConnection(client, credential).post("initialize", {})
                assert rejected.status_code == 401
                assert ARENA_TOKEN_HEADER in rejected.json()["detail"]
            assert (await client.get("/.well-known/oauth-protected-resource")).status_code == 404
            connection = _JudgeConnection(client, "token")
            await connection.initialize()
            judge.status = SubagentJobStatus.DONE
            assert (await connection.post("tools/list", {})).status_code == 401

    asyncio.run(scenario())


def test_judge_mcp_middleware_rejects_requests_without_a_credential(tmp_path: Path) -> None:
    """Behind any transport, the judge server answers an unauthenticated request with an MCP error."""

    async def scenario() -> None:
        subagents, service, _experiment_id, _judge = await _reviewing(tmp_path)
        app = build_judge_mcp_server(service, subagents).http_app(path="/")  # type: ignore[arg-type]
        async with app.lifespan(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:57341") as client:
                response = await _JudgeConnection(client, "not-a-credential").post("initialize", {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "test-judge", "version": "1"},
                })

        error = cast(dict[str, object], _message(response)["error"])
        assert error["code"] == -32600
        assert ARENA_TOKEN_HEADER in str(error["message"])

    asyncio.run(scenario())


def test_judge_lists_read_only_tools_and_its_two_actions(tmp_path: Path) -> None:
    """Read-only tools carry hints; the judge may move only to Develop, Success, or Fail."""

    async def scenario() -> None:
        subagents, service, _experiment_id, _judge = await _reviewing(tmp_path)
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, "token")
            await connection.initialize()
            listed = cast(dict[str, list[dict[str, object]]], (await connection.request("tools/list", {}))["result"])

        tools = {cast(str, tool["name"]): tool for tool in listed["tools"]}
        assert set(tools) == _JUDGE_READ_ONLY_TOOLS | _JUDGE_ACTION_TOOLS
        for name, tool in tools.items():
            assert cast(dict[str, object], tool["annotations"])["readOnlyHint"] is (name in _JUDGE_READ_ONLY_TOOLS)
        move = cast(dict[str, object], tools["move_experiment"]["inputSchema"])
        assert set(cast(list[str], move["required"])) == {"experiment_id", "column", "message"}
        column = cast(dict[str, dict[str, object]], move["properties"])["column"]
        assert column["enum"] == ["DEVELOP", "SUCCESS", "FAIL"]

    asyncio.run(scenario())


@pytest.mark.parametrize("assistant", [False, True])
def test_judge_tools_are_limited_to_the_bound_experiment(tmp_path: Path, assistant: bool) -> None:
    """The judge and assistant cannot read or act on another experiment through the bound endpoint."""

    async def scenario() -> None:
        subagents, service, experiment_id, _judge = await _reviewing(tmp_path, assistant=assistant)
        other = service.create(name="Other", slug="other", parent_id=experiment_id)
        other_job = SubagentJob(subagent="developer", launch_metadata={"experiment_id": other.id})
        subagents.jobs[other_job.run_id] = other_job
        evaluation = subagents.latest("evaluator")
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, "token")
            await connection.initialize()
            own = await connection.call("get_experiment", {"experiment_id": experiment_id})
            transcript = await connection.call("get_experiment_messages", {"experiment_id": experiment_id})
            evaluation_job = await connection.call("get_subagent_job", {"run_id": evaluation.run_id})
            metrics = await connection.call("list_experiment_metrics", {})
            rejected = [
                await connection.call(tool, arguments)
                for tool, arguments in (
                    ("get_experiment", {"experiment_id": other.id}),
                    ("get_experiment_messages", {"experiment_id": other.id}),
                    ("get_subagent_job", {"run_id": other_job.run_id}),
                    ("move_experiment", {"experiment_id": other.id, "column": "SUCCESS", "message": "Approve."}),
                    ("block_experiment", {"experiment_id": other.id, "reason": "Wrong experiment."}),
                )
            ]

        assert not own[0] and json.loads(own[1])["status"] == ("SUCCESS" if assistant else "JUDGE")
        assert not transcript[0] and "Build the policy." in json.loads(transcript[1])["text"]
        assert not evaluation_job[0] and json.loads(evaluation_job[1])["run_id"] == evaluation.run_id
        assert not metrics[0] and json.loads(metrics[1])[0]["key"] == "score"
        assert all(failed and experiment_id in text for failed, text in rejected)
        assert service.get(other.id).status is ExperimentStatus.DRAFT

    asyncio.run(scenario())


@pytest.mark.parametrize("assistant", [False, True])
def test_judge_acts_once_while_it_is_the_current_run(tmp_path: Path, assistant: bool) -> None:
    """A judge or assistant can send work to Develop once, counted as an automatic return."""

    async def scenario() -> None:
        subagents, service, experiment_id, judge = await _reviewing(tmp_path, assistant=assistant)
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, "token")
            await connection.initialize()
            sent_back = await connection.call("move_experiment", {
                "experiment_id": experiment_id, "column": "DEVELOP", "message": "Restore the original costs.",
            })
            again = await connection.call("move_experiment", {
                "experiment_id": experiment_id, "column": "SUCCESS", "message": "Approve.",
            })
            block = await connection.call("block_experiment", {"experiment_id": experiment_id, "reason": "Stuck."})

        assert not sent_back[0] and "ends your review" in json.loads(sent_back[1])["message"]
        assert again[0] and "no longer move or block" in again[1]
        assert block[0] and "no longer move or block" in block[1]
        experiment = service.get(experiment_id)
        assert (experiment.status, experiment.returns, experiment.block) == (
            ExperimentStatus.DEVELOP, int(not assistant), None,
        )
        assert judge.run_id not in subagents.stopped
        assert ("assistant" if assistant else "judge", "Restore the original costs.") in [
            (message.author, message.content) for message in subagents.latest("developer").messages
        ]

    asyncio.run(scenario())
