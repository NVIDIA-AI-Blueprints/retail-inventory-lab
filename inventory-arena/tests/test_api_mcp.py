# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the manager and judge FastMCP transports."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock, call

import httpx
import pytest
from fastmcp import Client

from evaluation_test_utils import record_evaluation
from eventbus_test_utils import wait_for_callbacks
from inventory_arena.cli import project_setup
from inventory_arena.config import ACPSubagentConfig, APIConfig
from inventory_arena.services.api.mcp import build_judge_http_app, build_judge_mcp_server, build_mcp_server
from inventory_arena.services.api.service import APIService
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import Experiment, ExperimentStatus, ExperimentSubagent
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.experiments.operations import ExperimentOperations
from inventory_arena.services.experiments.service import (
    EXPERIMENT_ID_METADATA_KEY,
    REVIEW_SEND_BACK_LIMIT,
    ExperimentService,
)
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    JUDGE_MCP_SERVER_NAME,
    JUDGE_TOKEN_HEADER,
    ACPSubagentBackend,
    SteeringDelivery,
    SubagentJob,
    SubagentJobStatus,
    SubagentNotConnectedError,
    SubagentService,
    SubagentSessionContext,
    SubagentSteeringCapability,
    SubagentSteeringError,
    SubagentTurnResult,
)
from inventory_arena.services.subagents.models import EXPERIMENT_JOB_ROLE_METADATA_KEY
from test_experiment_service import _ALIVE, _METRICS, _experiment_registry, _FakeSubagents, _latest, _reviewing
from test_subagent_service import _FakeBackend

_EXPECTED_TOOLS = {
    "list_experiments",
    "list_experiment_metrics",
    "get_experiment",
    "get_experiment_activity",
    "get_experiment_messages",
    "create_experiment",
    "add_experiment_message",
    "update_experiment",
    "pause_experiment",
    "restart_experiment",
    "delete_experiment",
    "cancel_experiment",
    "finish_experiment",
    "block_experiment",
    "retry_experiment",
    "dispatch_experiment",
    "continue_experiment_job",
    "steer_subagent",
    "stop_and_send_subagent",
    "list_subagents",
    "get_subagent_status",
    "get_subagent_job",
    "list_subagent_jobs",
    "list_pending_subagent_permissions",
    "resolve_subagent_permission",
    "stop_subagent",
}
_JUDGE_READ_ONLY_TOOLS = {"get_experiment", "get_experiment_messages", "get_subagent_job", "list_experiment_metrics"}
_JUDGE_LIFECYCLE_TOOLS = {"finish_experiment", "cancel_experiment", "dispatch_experiment", "block_experiment"}


def _services() -> tuple[MagicMock, MagicMock]:
    experiments = MagicMock()
    experiments.list_all.return_value = []
    experiments.list_metric_definitions.return_value = []
    subagents = MagicMock()
    subagents.list_jobs.return_value = []
    subagents.list_subagents.return_value = []
    subagents.resolve_permission = AsyncMock()
    return experiments, subagents


def _job(role: str, experiment_id: str = "experiment-1", **fields: object) -> SubagentJob:
    """Build a job linked to an experiment in one role."""
    return SubagentJob.model_validate({
        "subagent": role,
        "prompt": f"{role} work.",
        "launch_metadata": {EXPERIMENT_ID_METADATA_KEY: experiment_id, EXPERIMENT_JOB_ROLE_METADATA_KEY: role},
        **fields,
    })


def test_mcp_lists_process_evaluations_and_judge_reviews_as_non_resumable() -> None:
    """Evaluation retries require fresh requests and every review starts a new session."""
    experiments, subagents = _services()
    subagents.list_subagents.return_value = [
        {"name": "developer", "resumable": True},
        {"name": "evaluator", "resumable": False},
        {"name": "judge", "resumable": True},
    ]
    subagents.list_jobs.return_value = [
        SubagentJob(subagent="developer", prompt="Develop a candidate."),
        SubagentJob(
            subagent="evaluator",
            prompt="{}",
            launch_metadata={"experiment_job_role": "evaluator"},
        ),
        SubagentJob(
            subagent="developer",
            prompt="Evaluate the frozen candidate.",
            launch_metadata={"experiment_job_role": "evaluator"},
        ),
        _job("judge"),
    ]

    async def inspect_jobs() -> None:
        """Read the public job list through the manager transport."""
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool("list_subagent_jobs", {})

        jobs = json.loads(result.data)
        assert [job["resumable"] for job in jobs] == [True, False, False, False]

    asyncio.run(inspect_jobs())


def test_mcp_lists_stable_tool_surface_tags_and_annotations() -> None:
    """FastMCP publishes stable tools with matching tags and read-only hints."""
    experiments, subagents = _services()

    async def inspect_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            tools = await client.list_tools()

        tool_names = {item.name for item in tools}
        assert tool_names == _EXPECTED_TOOLS
        assert "finalize_experiment" not in tool_names
        assert not {"list_blocked_judge_items", "resume_judge_item"} & tool_names
        tags = {
            item.name: set(item.meta["fastmcp"]["tags"])  # type: ignore[index]
            for item in tools
        }
        assert tags["list_experiments"] == {"query"}
        assert tags["list_experiment_metrics"] == {"query"}
        assert tags["create_experiment"] == {"mutation"}
        assert tags["list_pending_subagent_permissions"] == {"query"}
        assert tags["resolve_subagent_permission"] == {"mutation"}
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
        dispatch = schemas["dispatch_experiment"]
        assert set(dispatch["properties"]) == {
            "experiment_id",
            "subagent",
            "message",
            "message_id",
            "thread_id",
        }
        assert set(dispatch["required"]) == {"experiment_id", "subagent"}
        assert dispatch["properties"]["subagent"]["enum"] == ["developer", "evaluator"]
        assert "dispatch_experiment_development" not in tool_names
        assert "dispatch_experiment_evaluation" not in tool_names
        assert set(schemas["finish_experiment"]["properties"]) == {"experiment_id"}
        assert set(schemas["block_experiment"]["required"]) == {"experiment_id", "message"}
        assert set(schemas["retry_experiment"]["required"]) == {"experiment_id"}
        for name in ("steer_subagent", "stop_and_send_subagent"):
            assert set(schemas[name]["properties"]) == {"run_id", "message", "message_id"}
            assert set(schemas[name]["required"]) == {"run_id", "message", "message_id"}

    asyncio.run(inspect_tools())


def test_mcp_and_shared_operation_return_identical_results() -> None:
    """MCP preserves the shared JSON-string operation result."""
    experiments, subagents = _services()
    operations = ExperimentOperations(experiments, subagents)

    async def compare_results() -> None:
        expected = await operations.list_experiments()
        expected_metrics = await operations.list_experiment_metrics()
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool("list_experiments", {})
            metrics = await client.call_tool("list_experiment_metrics", {})
        assert result.data == expected
        assert json.loads(result.data) == []
        assert metrics.data == expected_metrics
        assert json.loads(metrics.data) == []

    asyncio.run(compare_results())


def test_mcp_adds_a_message_without_dispatching_a_worker() -> None:
    """Managers can persist instructions independently of a board transition."""
    experiments, subagents = _services()
    message = ConversationMessage(id="message-1", author="user", content="Try a smaller model.")
    experiments.add_message.return_value = message
    experiments.dispatch = AsyncMock()

    async def call_tool() -> None:
        """Read the attributed message returned by the transport."""
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "add_experiment_message",
                {"experiment_id": "experiment-1", "content": message.content, "message_id": message.id},
            )
        assert json.loads(result.data) == message.model_dump(mode="json")

    asyncio.run(call_tool())
    experiments.add_message.assert_called_once_with("experiment-1", message.content, message_id=message.id)
    experiments.dispatch.assert_not_awaited()


def test_mcp_reads_bounded_conversation_pages() -> None:
    """The read-only tool exposes attributed text and an explicit next offset."""
    experiments, subagents = _services()
    experiments.get_messages.return_value = [ConversationMessage(author="user", content="First.\nSecond.")]

    async def read_pages() -> None:
        """Read adjacent pages and reject an over-budget request."""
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


@pytest.mark.parametrize("subagent", ["developer", "evaluator"])
def test_mcp_dispatches_selected_worker_role(subagent: ExperimentSubagent) -> None:
    """One public tool routes development or the fixed policy handoff without paths."""
    experiments, subagents = _services()
    message = "Implement the approved plan."
    thread_id = "developer-thread" if subagent == "developer" else None
    experiment = MagicMock()
    status = "EVALUATE" if subagent == "evaluator" else "DEVELOP"
    experiment.model_dump.return_value = {"id": "experiment-1", "status": status}
    job = MagicMock()
    job.model_dump.return_value = {"run_id": "evaluation-1"}
    experiments.get.return_value = experiment
    experiments.dispatch = AsyncMock(return_value=job)

    async def call_tool() -> None:
        """Dispatch through the real MCP boundary and inspect its receipt."""
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "dispatch_experiment",
                {
                    "experiment_id": "experiment-1",
                    "subagent": subagent,
                    "message": message,
                    "message_id": "dispatch-message-1",
                    "thread_id": thread_id,
                },
            )
        assert result.is_error is False
        payload = json.loads(result.data)
        assert payload["experiment"]["status"] == status
        assert ("Evaluation" if subagent == "evaluator" else "Development") in payload["message"]
        assert "judge" in payload["message"]

    asyncio.run(call_tool())
    experiments.dispatch.assert_awaited_once_with(
        "experiment-1",
        subagent,
        message=message,
        thread_id=thread_id,
        message_id="dispatch-message-1",
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"experiment_id": "experiment-1"},
        {"subagent": "developer", "message": "Implement the plan."},
        {"experiment_id": "experiment-1", "subagent": "judge", "message": "Implement the plan."},
        {"experiment_id": "experiment-1", "subagent": "evaluator", "inputs": {}},
        {"experiment_id": "experiment-1", "subagent": "developer", "message": "Implement.", "inputs": {}},
    ],
)
def test_mcp_dispatch_requires_an_experiment_and_supported_worker(arguments: dict[str, object]) -> None:
    """Missing fields and unsupported worker names, including the judge, fail before reaching the service."""
    experiments, subagents = _services()
    experiments.dispatch = AsyncMock()

    async def call_tool() -> None:
        """Inspect schema rejections through the actual MCP transport."""
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool("dispatch_experiment", arguments, raise_on_error=False)
        assert result.is_error is True

    asyncio.run(call_tool())
    experiments.dispatch.assert_not_awaited()


@pytest.mark.parametrize(
    "arguments",
    [
        {"subagent": "developer", "message": "   "},
        {"subagent": "evaluator", "message": ""},
        {"subagent": "evaluator", "thread_id": "developer-thread"},
    ],
)
def test_mcp_rejects_incompatible_worker_arguments_before_dispatch(
    tmp_path: Path,
    arguments: dict[str, object],
) -> None:
    """Invalid argument combinations cannot launch a worker or mutate state."""
    _mock_experiments, subagents = _services()
    real_subagents = SubagentService(
        backends={
            "developer": ACPSubagentBackend(
                name="developer",
                config=ACPSubagentConfig(type="acp", command="agent"),
                description="Develop a policy",
            ),
        },
        registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda record: record.run_id),
        workspace_root=tmp_path,
    )
    subagents.dispatch = AsyncMock(side_effect=real_subagents.dispatch)
    experiments = ExperimentService(
        registry=Registry(tmp_path / "experiments", record_type=Experiment, key=lambda record: record.id),
        repo_root=tmp_path,
        subagents=subagents,
    )
    experiment = experiments.create(name="Validate arguments", slug="validate-arguments")
    original = experiments.get(experiment.id).model_dump()

    async def call_tool() -> None:
        """Exercise the owning service's validation through one public endpoint."""
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "dispatch_experiment",
                {"experiment_id": experiment.id, **arguments},
                raise_on_error=False,
            )
        assert result.is_error is True
        error_message = result.content[0].text
        if arguments["subagent"] == "developer":
            assert "message" in error_message
        else:
            assert ("message" if "message" in arguments else "thread") in error_message

    asyncio.run(call_tool())
    assert experiments.get(experiment.id).model_dump() == original
    subagents.dispatch.assert_not_awaited()
    assert real_subagents.list_jobs() == []


def test_mcp_finish_rejects_caller_supplied_metrics() -> None:
    """Finishing promotes evaluated metrics; the MCP boundary accepts no metric values."""
    experiments, subagents = _services()
    experiments.finish = AsyncMock()

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "finish_experiment",
                {"experiment_id": "experiment-1", "metrics": {"mean_total_cost": 1.0}},
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "metrics" in result.content[0].text

    asyncio.run(call_tool())
    experiments.finish.assert_not_called()


def test_mcp_preserves_service_rejection_messages() -> None:
    """Service validation messages remain visible with the MCP error flag."""
    experiments, subagents = _services()
    experiments.create.side_effect = ValueError("invalid slug")

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "create_experiment",
                {"name": "Invalid", "slug": "../invalid"},
                raise_on_error=False,
            )
        assert result.is_error is True
        assert result.content[0].text == "invalid slug"

    asyncio.run(call_tool())


def test_mcp_returns_actionable_subagent_startup_errors() -> None:
    """ACP startup failures are actionable MCP tool errors."""
    experiments, subagents = _services()
    experiments.dispatch = AsyncMock(
        side_effect=SubagentNotConnectedError(
            "ACP initialization failed for subagent developer: Connection closed\n"
            "ACP subprocess stderr:\nnpm error package not found"
        )
    )

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "dispatch_experiment",
                {"experiment_id": "experiment-1", "subagent": "developer", "message": "Implement the plan."},
                raise_on_error=False,
            )
        assert result.is_error is True
        assert "Connection closed" in result.content[0].text
        assert "npm error package not found" in result.content[0].text

    asyncio.run(call_tool())


def test_mcp_exposes_finish_block_and_retry_through_the_experiment_service() -> None:
    """Managers finish, block a stage, and retry it; a retry returns the new job's receipt."""
    experiments, subagents = _services()
    experiment = MagicMock()
    experiment.model_dump.return_value = {"id": "experiment-1", "status": "JUDGE"}
    experiments.get.return_value = experiment
    experiments.finish = AsyncMock(return_value=experiment)
    experiments.block = AsyncMock(return_value=experiment)
    review = _job("judge")
    experiments.retry = AsyncMock(return_value=review)

    async def call_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            finished = await client.call_tool("finish_experiment", {"experiment_id": "experiment-1"})
            blocked = await client.call_tool(
                "block_experiment",
                {"experiment_id": "experiment-1", "message": "Restore the model endpoint."},
            )
            retried = await client.call_tool("retry_experiment", {"experiment_id": "experiment-1"})
            await client.call_tool(
                "retry_experiment",
                {"experiment_id": "experiment-1", "expected_block_created_at": "2026-01-02T03:04:05.000006Z"},
            )

        assert finished.data == "success"
        assert finished.is_error is False
        assert blocked.data == "success"
        receipt = json.loads(retried.data)
        assert receipt["job"]["run_id"] == review.run_id
        assert receipt["experiment"] == {"id": "experiment-1", "status": "JUDGE"}
        assert receipt["message"].startswith("Judge review is running asynchronously")

    asyncio.run(call_tools())

    experiments.finish.assert_awaited_once_with("experiment-1")
    experiments.block.assert_awaited_once_with("experiment-1", "Restore the model endpoint.")
    assert experiments.retry.await_args_list == [
        call("experiment-1", expected_block_created_at=None),
        call("experiment-1", expected_block_created_at=datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=UTC)),
    ]


def test_mcp_steers_and_stops_and_sends_through_the_experiment_service() -> None:
    """Live steering returns the delivery; Stop and send returns the replacement run's receipt."""
    experiments, subagents = _services()
    delivery = SteeringDelivery(message_id="steer-1", content="Use the smaller network.", outcome="injected")
    replacement = _job("developer", thread_id="developer-thread")
    experiment = MagicMock()
    experiment.model_dump.return_value = {"id": "experiment-1", "status": "DEVELOP"}
    experiments.get.return_value = experiment
    experiments.steer = AsyncMock(side_effect=[delivery, SubagentSteeringError("The run is not running.")])
    experiments.stop_and_send = AsyncMock(return_value=replacement)

    async def call_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            steered = await client.call_tool(
                "steer_subagent",
                {"run_id": "run-1", "message": "Use the smaller network.", "message_id": "steer-1"},
            )
            rejected = await client.call_tool(
                "steer_subagent",
                {"run_id": "run-1", "message": "Too late.", "message_id": "steer-2"},
                raise_on_error=False,
            )
            sent = await client.call_tool(
                "stop_and_send_subagent",
                {"run_id": "run-1", "message": "Export now.", "message_id": "send-1"},
            )

        assert json.loads(steered.data) == delivery.model_dump(mode="json")
        assert rejected.is_error
        assert rejected.content[0].text == "The run is not running."
        receipt = json.loads(sent.data)
        assert receipt["job"]["run_id"] == replacement.run_id
        assert receipt["message"].startswith("Development is running asynchronously")

    asyncio.run(call_tools())

    first_steer = experiments.steer.await_args_list[0]
    assert first_steer.args == ("run-1",)
    assert first_steer.kwargs == {"content": "Use the smaller network.", "message_id": "steer-1"}
    experiments.stop_and_send.assert_awaited_once_with("run-1", content="Export now.", message_id="send-1")
    experiments.get.assert_called_with("experiment-1")


def test_mcp_reports_steering_status_with_subagent_jobs() -> None:
    """A job read tells the manager whether live steering can reach it now."""
    experiments, subagents = _services()
    job = _job("developer", status=SubagentJobStatus.RUNNING)
    subagents.get_job.return_value = job
    subagents.steering_status.return_value = SubagentSteeringCapability(supported=True, connection_generation=4)

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool("get_subagent_job", {"run_id": job.run_id})
        payload = json.loads(result.data)
        assert payload["run_id"] == job.run_id
        assert payload["steering_status"] == {"supported": True, "connection_generation": 4, "reason": None}

    asyncio.run(call_tool())
    subagents.steering_status.assert_called_once_with(job.run_id)


def test_mcp_exposes_subagent_permission_decisions_through_arena() -> None:
    """MCP lists pending choices and submits the user's selected option."""
    experiments, subagents = _services()
    permission = MagicMock()
    permission.model_dump.return_value = {
        "run_id": "run-1",
        "permission_id": "permission-1",
        "tool_status": "pending",
        "permission_options": [{"option_id": "allow-once", "name": "Allow once", "kind": "allow_once"}],
    }
    subagents.list_pending_permissions.return_value = [permission]

    async def call_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            listed = await client.call_tool("list_pending_subagent_permissions", {"run_id": "run-1"})
            resolved = await client.call_tool(
                "resolve_subagent_permission",
                {
                    "run_id": "run-1",
                    "permission_id": "permission-1",
                    "option_id": "allow-once",
                },
            )

        assert json.loads(listed.data) == [permission.model_dump.return_value]
        assert resolved.data == "success"
        subagents.list_pending_permissions.assert_called_once_with("run-1")
        subagents.resolve_permission.assert_awaited_once_with("run-1", "permission-1", "allow-once")

    asyncio.run(call_tools())


@pytest.mark.parametrize(
    "tool_name",
    ["update_experiment", "pause_experiment", "restart_experiment", "delete_experiment", "cancel_experiment"],
)
def test_mcp_acknowledges_existing_experiment_mutations(tool_name: str) -> None:
    """Successful updates return an acknowledgment instead of echoing the record."""
    experiments, subagents = _services()
    for method in ("pause", "restart", "cancel", "delete"):
        setattr(experiments, method, AsyncMock())

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(tool_name, {"experiment_id": "experiment-1"})
        assert result.data == "success"
        assert result.is_error is False

    asyncio.run(call_tool())
    method = getattr(experiments, tool_name.removesuffix("_experiment"))
    assert method.call_count == 1


def test_mcp_preserves_finalization_errors() -> None:
    """A rejected finalization must retain its error rather than acknowledge success."""
    experiments, subagents = _services()
    experiments.finish = AsyncMock(side_effect=ValueError("Report is missing."))

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "finish_experiment", {"experiment_id": "experiment-1"}, raise_on_error=False
            )
        assert result.is_error is True
        assert result.content[0].text == "Report is missing."

    asyncio.run(call_tool())


# The judge endpoint authenticates HTTP headers, so these tests speak JSON-RPC over HTTP.


class _JudgeSubagents(_FakeSubagents):
    """Fake subagents whose judge runs carry in-memory credentials, like SubagentService."""

    def __init__(self) -> None:
        super().__init__()
        self.credentials: dict[str, str] = {}

    def credential(self, job: SubagentJob) -> str:
        """Issue the credential that a judge session would carry."""
        token = f"credential-{job.run_id}"
        self.credentials[token] = job.run_id
        return token

    def resolve_judge_token(self, token: str | None) -> str | None:
        """Resolve a credential while its run has not ended."""
        run_id = self.credentials.get(token or "")
        if run_id is None or self.jobs[run_id].status not in _ALIVE:
            return None
        return run_id


_PROTOCOL_VERSION = "2025-06-18"


class _JudgeConnection:
    """One MCP session with the judge endpoint, speaking JSON-RPC over HTTP."""

    def __init__(self, client: httpx.AsyncClient, token: str | None, path: str = "/") -> None:
        self._client = client
        self._token = token
        self._path = path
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
            headers[JUDGE_TOKEN_HEADER] = self._token
        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id
        body: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not method.startswith("notifications/"):
            self._request_id += 1
            body["id"] = self._request_id
        return await self._client.post(self._path, headers=headers, json=body)

    async def initialize(self) -> dict[str, object]:
        """Open the session the way an agent does when its MCP server starts."""
        response = await self.post("initialize", {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "test-judge", "version": "1"},
        })
        assert response.status_code == 200, response.text
        self._session_id = response.headers["mcp-session-id"]
        assert (await self.post("notifications/initialized")).status_code == 202
        return _message(response)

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
async def _judge_endpoint(
    experiments: ExperimentService, subagents: _JudgeSubagents,
) -> AsyncIterator[httpx.AsyncClient]:
    """Serve the judge endpoint behind its credential gate in this event loop."""
    app = build_judge_http_app(build_judge_mcp_server(experiments, subagents), subagents)  # type: ignore[arg-type]
    async with app.lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:57341") as client:
            yield client


def test_judge_endpoint_requires_a_live_judge_credential(tmp_path: Path) -> None:
    """Missing, unknown, and revoked credentials are rejected; in-process calls carry none."""

    async def scenario() -> None:
        subagents = _JudgeSubagents()
        service, _, _, judge = await _reviewing(tmp_path, subagents=subagents)
        token = subagents.credential(judge)
        async with _judge_endpoint(service, subagents) as client:
            for credential in (None, "not-a-credential"):
                rejected = await _JudgeConnection(client, credential).post("initialize", {})
                assert rejected.status_code == 401
                assert JUDGE_TOKEN_HEADER in rejected.json()["detail"]
            discovery = await client.get("/.well-known/oauth-protected-resource")
            assert discovery.status_code == 404
            connection = _JudgeConnection(client, token)
            initialized = await connection.initialize()
            server = cast(dict[str, dict[str, str]], initialized["result"])["serverInfo"]
            assert server["name"] == "Inventory Agent Judge Tools"
            judge.status = SubagentJobStatus.DONE
            assert (await connection.post("tools/list", {})).status_code == 401
        # Without HTTP headers the MCP middleware itself refuses every request.
        with pytest.raises(Exception):  # noqa: B017 - the client reports the refusal in its own terms.
            async with Client(build_judge_mcp_server(service, subagents)):  # type: ignore[arg-type]
                pass

    asyncio.run(scenario())


def test_judge_mcp_middleware_rejects_requests_without_a_credential(tmp_path: Path) -> None:
    """Behind any transport, the judge server answers an unauthenticated request with an MCP error."""

    async def scenario() -> None:
        subagents = _JudgeSubagents()
        service, _, _, _ = await _reviewing(tmp_path, subagents=subagents)
        # Serve the MCP transport without the HTTP credential gate.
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
        assert JUDGE_TOKEN_HEADER in str(error["message"])

    asyncio.run(scenario())


def test_judge_lists_its_tools_while_the_session_starts(tmp_path: Path) -> None:
    """A pending review can initialize; read-only tools carry hints so the agent need not ask."""

    async def scenario() -> None:
        subagents = _JudgeSubagents()
        service, _, _, judge = await _reviewing(tmp_path, subagents=subagents)
        assert judge.status is SubagentJobStatus.PENDING
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, subagents.credential(judge))
            await connection.initialize()
            listed = cast(dict[str, list[dict[str, object]]], (await connection.request("tools/list", {}))["result"])

        tools = {cast(str, tool["name"]): tool for tool in listed["tools"]}
        assert set(tools) == _JUDGE_READ_ONLY_TOOLS | _JUDGE_LIFECYCLE_TOOLS
        for name, tool in tools.items():
            annotations = cast(dict[str, object], tool["annotations"])
            assert annotations["readOnlyHint"] is (name in _JUDGE_READ_ONLY_TOOLS)
        schemas = {name: cast(dict[str, object], tool["inputSchema"]) for name, tool in tools.items()}
        dispatch = cast(dict[str, dict[str, object]], schemas["dispatch_experiment"]["properties"])
        assert set(dispatch) == {"experiment_id", "message", "subagent"}
        assert set(cast(list[str], schemas["dispatch_experiment"]["required"])) == {"experiment_id", "message"}
        subagent = dispatch["subagent"]
        assert subagent.get("enum", [subagent.get("const")]) == ["developer"]
        assert set(cast(dict[str, object], schemas["finish_experiment"]["properties"])) == {"experiment_id"}
        assert set(cast(list[str], schemas["cancel_experiment"]["required"])) == {"experiment_id", "reason"}
        assert set(cast(list[str], schemas["block_experiment"]["required"])) == {"experiment_id", "message"}

    asyncio.run(scenario())


def test_judge_tools_are_limited_to_the_bound_experiment(tmp_path: Path) -> None:
    """The review reads its own experiment and jobs and cannot read or act on another experiment."""

    async def scenario() -> None:
        subagents = _JudgeSubagents()
        service, _, experiment, judge = await _reviewing(tmp_path, subagents=subagents)
        other = service.create(name="Other", slug="other", parent_id=experiment.id)
        other_job = _job("developer", experiment_id=other.id)
        subagents.jobs[other_job.run_id] = other_job
        evaluation = _latest(subagents, "evaluator")
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, subagents.credential(judge))
            await connection.initialize()
            own = await connection.call("get_experiment", {"experiment_id": experiment.id})
            transcript = await connection.call("get_experiment_messages", {"experiment_id": experiment.id})
            evaluation_job = await connection.call("get_subagent_job", {"run_id": evaluation.run_id})
            metrics = await connection.call("list_experiment_metrics", {})
            rejected = [
                await connection.call(tool, arguments)
                for tool, arguments in (
                    ("get_experiment", {"experiment_id": other.id}),
                    ("get_experiment_messages", {"experiment_id": other.id}),
                    ("get_subagent_job", {"run_id": other_job.run_id}),
                    ("get_subagent_job", {"run_id": "subagent-run-missing"}),
                    ("finish_experiment", {"experiment_id": other.id}),
                    ("cancel_experiment", {"experiment_id": other.id, "reason": "Wrong experiment."}),
                    ("dispatch_experiment", {"experiment_id": other.id, "message": "Wrong experiment."}),
                    ("block_experiment", {"experiment_id": other.id, "message": "Wrong experiment."}),
                )
            ]

        assert not own[0] and json.loads(own[1])["id"] == experiment.id
        assert json.loads(own[1])["status"] == "JUDGE"
        assert not transcript[0] and "Develop the policy." in json.loads(transcript[1])["text"]
        assert not evaluation_job[0]
        evaluation_payload = json.loads(evaluation_job[1])
        assert evaluation_payload["response"] == evaluation.response
        assert evaluation_payload["steering_status"]["supported"] is False
        assert not metrics[0] and json.loads(metrics[1])
        assert all(failed for failed, _ in rejected)
        assert all(experiment.id in text for _, text in rejected)
        assert service.get(other.id).status is ExperimentStatus.DRAFT
        current = service.get(experiment.id)
        assert (current.status, current.judge_action, current.block) == (ExperimentStatus.JUDGE, None, None)

    asyncio.run(scenario())


def test_judge_applies_one_lifecycle_action_and_receives_a_receipt(tmp_path: Path) -> None:
    """Concurrent and repeated calls from one review apply its action once."""

    async def scenario() -> None:
        subagents = _JudgeSubagents()
        service, _, experiment, judge = await _reviewing(tmp_path, subagents=subagents)
        arguments = {"experiment_id": experiment.id}
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, subagents.credential(judge))
            await connection.initialize()
            outcomes = await asyncio.gather(
                connection.call("finish_experiment", arguments),
                connection.call("finish_experiment", arguments),
            )
            repeated = await connection.call("cancel_experiment", {**arguments, "reason": "Changed my mind."})

        successes = [json.loads(text) for failed, text in outcomes if not failed]
        failures = [text for failed, text in outcomes if failed]
        assert len(successes) == 1 and len(failures) == 1
        receipt = successes[0]
        assert (receipt["applied"], receipt["experiment_id"], receipt["status"]) == (
            "finish_experiment", experiment.id, "SUCCESS",
        )
        assert receipt["metrics"] == _METRICS
        assert "make no further tool calls" in receipt["message"]
        assert "already applied finish_experiment" in failures[0]
        assert repeated[0] and "already applied finish_experiment" in repeated[1]
        finished = service.get(experiment.id)
        assert finished.status is ExperimentStatus.SUCCESS
        assert finished.judge_action is not None
        assert (finished.judge_action.run_id, finished.judge_action.tool) == (judge.run_id, "finish_experiment")

    asyncio.run(scenario())


@pytest.mark.parametrize("exhausted", [False, True], ids=["sent-back", "limit-reached"])
def test_judge_send_back_receipt_reports_its_outcome(tmp_path: Path, exhausted: bool) -> None:
    """A send-back resumes the developer, or fails the experiment once the send-backs are used."""

    async def scenario() -> None:
        subagents = _JudgeSubagents()
        registry = _experiment_registry(tmp_path / "experiments")
        service, _, experiment, judge = await _reviewing(tmp_path, subagents=subagents, registry=registry)
        if exhausted:
            stored = registry.get(experiment.id)
            assert stored is not None
            stored.review_send_backs = REVIEW_SEND_BACK_LIMIT
            registry.save(stored)
        dispatches = len(subagents.dispatches)
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, subagents.credential(judge))
            await connection.initialize()
            evaluator = await connection.call(
                "dispatch_experiment",
                {"experiment_id": experiment.id, "subagent": "evaluator", "message": "Evaluate again."},
            )
            assert evaluator[0]
            assert len(subagents.dispatches) == dispatches
            failed, text = await connection.call(
                "dispatch_experiment", {"experiment_id": experiment.id, "message": "Remove the seed lookup."},
            )

        assert not failed
        receipt = json.loads(text)
        current = service.get(experiment.id)
        assert receipt["applied"] == "dispatch_experiment"
        if exhausted:
            assert (receipt["outcome"], receipt["status"]) == ("failed", "FAIL")
            assert f"All {REVIEW_SEND_BACK_LIMIT} review send-backs" in receipt["message"]
            assert current.status is ExperimentStatus.FAIL
            assert len(subagents.dispatches) == dispatches
        else:
            developer = _latest(subagents, "developer")
            assert (receipt["outcome"], receipt["status"]) == ("sent_back", "DEVELOP")
            assert receipt["developer_run_id"] == developer.run_id
            assert (receipt["review_send_backs"], receipt["remaining_send_backs"]) == (1, REVIEW_SEND_BACK_LIMIT - 1)
            assert developer.messages[-1].content == "Remove the seed lookup."
            assert developer.messages[-1].author == "judge"
            assert current.current_run_id == developer.run_id

    asyncio.run(scenario())


@pytest.mark.parametrize("tool", ["cancel_experiment", "block_experiment"])
def test_judge_cancel_and_block_receipts(tmp_path: Path, tool: str) -> None:
    """Cancelling fails the experiment; blocking holds the Judge stage for a person."""

    async def scenario() -> None:
        subagents = _JudgeSubagents()
        service, _, experiment, judge = await _reviewing(tmp_path, subagents=subagents)
        arguments = {"experiment_id": experiment.id}
        arguments["reason" if tool == "cancel_experiment" else "message"] = "The policy reads the protocol's seeds."
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, subagents.credential(judge))
            await connection.initialize()
            failed, text = await connection.call(tool, arguments)

        assert not failed, text
        receipt = json.loads(text)
        current = service.get(experiment.id)
        assert receipt["applied"] == tool
        assert receipt["status"] == current.status.value
        if tool == "cancel_experiment":
            assert current.status is ExperimentStatus.FAIL
        else:
            assert current.status is ExperimentStatus.JUDGE
            assert receipt["block"]["reason"] == "The policy reads the protocol's seeds."
            assert receipt["block"]["retry_role"] == "judge"
        assert judge.status is SubagentJobStatus.PENDING

    asyncio.run(scenario())


def test_only_the_current_review_can_act_through_the_endpoint(tmp_path: Path) -> None:
    """A live review that is no longer current may still read, but its lifecycle calls are rejected."""

    async def scenario() -> None:
        subagents = _JudgeSubagents()
        registry = _experiment_registry(tmp_path / "experiments")
        service, _, experiment, stale = await _reviewing(tmp_path, subagents=subagents, registry=registry)
        current = _job("judge", experiment_id=experiment.id, thread_id="judge-thread-current")
        subagents.jobs[current.run_id] = current
        stored = registry.get(experiment.id)
        assert stored is not None
        stored.current_run_id = current.run_id
        registry.save(stored)
        before = service.get(experiment.id)
        async with _judge_endpoint(service, subagents) as client:
            connection = _JudgeConnection(client, subagents.credential(stale))
            await connection.initialize()
            readable = await connection.call("get_experiment", {"experiment_id": experiment.id})
            finish = await connection.call("finish_experiment", {"experiment_id": experiment.id})

        assert not readable[0]
        assert finish[0] and "not the current review" in finish[1]
        assert service.get(experiment.id) == before

    asyncio.run(scenario())


def test_mcp_reports_review_and_block_state_like_the_dashboard(tmp_path: Path) -> None:
    """Managers see the same running, judging, and blocked flags and the review's runs."""

    async def scenario() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        judge.status = SubagentJobStatus.RUNNING
        async with Client(build_mcp_server(service, subagents)) as client:  # type: ignore[arg-type]
            listed = json.loads((await client.call_tool("list_experiments", {})).data)[0]
            activity = json.loads((await client.call_tool(
                "get_experiment_activity", {"experiment_id": experiment.id},
            )).data)
            await service.block(experiment.id, "Waiting for the cluster owner.")
            blocked = json.loads((await client.call_tool("get_experiment", {"experiment_id": experiment.id})).data)

        assert (listed["is_running"], listed["is_judging"], listed["is_blocked"]) == (False, True, False)
        assert listed["is_review_queued"] is False
        assert "is_awaiting_approval" not in listed
        assert activity["experiment"]["is_judging"] is True
        assert [job["run_id"] for job in activity["judge_jobs"]] == [judge.run_id]
        assert all(job["run_id"] != judge.run_id for job in activity["developer_jobs"] + activity["evaluator_jobs"])
        assert blocked["is_blocked"] is True
        assert blocked["block"]["reason"] == "Waiting for the cluster owner."

    asyncio.run(scenario())


class _HttpJudgeBackend(_FakeBackend):
    """Judge agent that reaches Arena's judge endpoint over HTTP with its session's credential.

    Like codex-acp, it opens the injected MCP server while the session is created.
    """

    name = "judge"
    resumable = False
    description = "Judge agent"

    def __init__(self) -> None:
        super().__init__()
        self.client: httpx.AsyncClient | None = None
        self.experiment_id = ""
        self.tokens: dict[str, str] = {}
        self.session_tools: list[str] = []
        self.results: list[tuple[bool, str]] = []

    def _connection(self, token: str) -> _JudgeConnection:
        assert self.client is not None
        return _JudgeConnection(self.client, token, path="/mcp-judge/")

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Start the injected server and list its tools before the session exists."""
        assert context is not None
        (server,) = context.mcp_servers
        assert (server.name, server.url) == (JUDGE_MCP_SERVER_NAME, _JUDGE_URL)
        ((header, token),) = server.headers
        assert header == JUDGE_TOKEN_HEADER
        connection = self._connection(token)
        await connection.initialize()
        listed = cast(dict[str, list[dict[str, str]]], (await connection.request("tools/list", {}))["result"])
        self.session_tools = sorted(tool["name"] for tool in listed["tools"])
        thread_id = f"judge-session-{len(self.tokens) + 1}"
        self.tokens[thread_id] = token
        return thread_id

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Finish the experiment, try to act again, and reply."""
        self.prompts.append((thread_id, message))
        connection = self._connection(self.tokens[thread_id])
        await connection.initialize()
        for _ in range(2):
            self.results.append(await connection.call("finish_experiment", {"experiment_id": self.experiment_id}))
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="The policy passes the review.")


_JUDGE_URL = "http://127.0.0.1:57341/mcp-judge/"


def test_judge_session_reaches_its_tools_during_session_start_and_finishes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end: the credential works while the session starts, acts once, and is revoked at the end."""
    session_root = tmp_path / "system-tmp"
    session_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(session_root))

    async def scenario() -> None:
        event_bus = EventBus()
        backend = _HttpJudgeBackend()
        subagents = SubagentService(
            backends={"judge": backend},  # type: ignore[dict-item]
            registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda record: record.run_id),
            event_bus=event_bus,
            workspace_root=tmp_path,
            judge_mcp_url=_JUDGE_URL,
        )
        registry = _experiment_registry(tmp_path / "experiments")
        experiments = ExperimentService(
            registry=registry, repo_root=tmp_path, subagents=subagents, event_bus=event_bus,
        )
        experiment = experiments.create(name="Reviewed policy", slug="reviewed-policy")
        assert experiment.report_md_path is not None
        experiments.artifact_path(experiment.report_md_path).write_text("# Report\n", encoding="utf-8")
        evaluation_jobs: dict[str, SubagentJob] = {}
        record_evaluation(experiments, registry, experiment.id, _METRICS, jobs=evaluation_jobs)
        for job in evaluation_jobs.values():
            subagents._registry.save(job)
        backend.experiment_id = experiment.id
        api = APIService(config=APIConfig(), experiments=experiments, subagents=subagents, event_bus=event_bus)
        experiments.start_progression()
        async with api.app.router.lifespan_context(api.app):
            transport = httpx.ASGITransport(app=api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:57341") as client:
                backend.client = client
                await experiments.block(experiment.id, "Start the review by retrying it.")

                # The retry holds the experiment's lock while the session starts.
                judge = await experiments.retry(experiment.id)
                for _ in range(500):
                    if subagents.get_job(judge.run_id).status is SubagentJobStatus.DONE:
                        break
                    await asyncio.sleep(0.01)
                await wait_for_callbacks(event_bus)
                token = backend.tokens[str(subagents.get_job(judge.run_id).thread_id)]
                revoked = await _JudgeConnection(client, token, path="/mcp-judge/").post("initialize", {})
        await subagents.close()

        assert backend.session_tools == sorted(_JUDGE_READ_ONLY_TOOLS | _JUDGE_LIFECYCLE_TOOLS)
        (first_failed, first), (second_failed, second) = backend.results
        assert not first_failed and json.loads(first)["status"] == "SUCCESS"
        assert second_failed and "already applied finish_experiment" in second
        finished = experiments.get(experiment.id)
        assert finished.status is ExperimentStatus.SUCCESS
        assert finished.metrics == _METRICS
        assert finished.judge_action is not None and finished.judge_action.run_id == judge.run_id
        reply = finished.messages[-1]
        assert (reply.author, reply.run_id, reply.content) == ("judge", judge.run_id, "The policy passes the review.")
        assert revoked.status_code == 401
        assert list(session_root.iterdir()) == []

    asyncio.run(scenario())
