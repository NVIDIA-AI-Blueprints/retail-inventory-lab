# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the FastMCP API transport."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastmcp import Client
from langchain_core.messages import AIMessage

from inventory_arena.cli import project_setup
from inventory_arena.config import ACPSubagentConfig
from inventory_arena.services.api.mcp import JUDGE_LIFECYCLE_TOOL_NAMES, build_judge_mcp_server, build_mcp_server
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import Experiment, ExperimentSubagent
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.experiments.operations import ExperimentOperations
from inventory_arena.services.experiments.service import ExperimentService
from inventory_arena.services.inbox import JudgeInboxItem, JudgeInboxService
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ACPSubagentBackend,
    SubagentJob,
    SubagentNotConnectedError,
    SubagentService,
)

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
    "dispatch_experiment",
    "continue_experiment_job",
    "list_subagents",
    "get_subagent_status",
    "get_subagent_job",
    "list_subagent_jobs",
    "list_pending_subagent_permissions",
    "resolve_subagent_permission",
    "stop_subagent",
    "list_blocked_judge_items",
    "resume_judge_item",
}


def _services() -> tuple[MagicMock, MagicMock, MagicMock]:
    experiments = MagicMock()
    experiments.list_all.return_value = []
    experiments.list_metric_definitions.return_value = []
    subagents = MagicMock()
    subagents.list_jobs.return_value = []
    subagents.list_subagents.return_value = []
    subagents.resolve_permission = AsyncMock()
    judge_inbox = MagicMock()
    judge_inbox.list_blocked.return_value = []
    return experiments, subagents, judge_inbox


def test_mcp_lists_process_and_legacy_evaluations_as_non_resumable() -> None:
    """Evaluation retries require fresh requests even for old agent-backed jobs."""
    experiments, subagents, judge_inbox = _services()
    subagents.list_subagents.return_value = [
        {"name": "developer", "resumable": True},
        {"name": "evaluator", "resumable": False},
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
    ]

    async def inspect_jobs() -> None:
        """Read the public job list through the manager transport."""
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            result = await client.call_tool("list_subagent_jobs", {})

        jobs = json.loads(result.data)
        assert [job["resumable"] for job in jobs] == [True, False, False]

    asyncio.run(inspect_jobs())


def test_mcp_lists_stable_tool_surface_tags_and_annotations() -> None:
    """FastMCP publishes stable tools with matching tags and read-only hints."""
    experiments, subagents, judge_inbox = _services()

    async def inspect_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            tools = await client.list_tools()

        tool_names = {item.name for item in tools}
        assert tool_names == _EXPECTED_TOOLS
        assert "finalize_experiment" not in tool_names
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
        dispatch = next(item for item in tools if item.name == "dispatch_experiment")
        assert set(dispatch.input_schema["properties"]) == {
            "experiment_id",
            "subagent",
            "message",
            "message_id",
            "thread_id",
        }
        assert set(dispatch.input_schema["required"]) == {"experiment_id", "subagent"}
        assert dispatch.input_schema["properties"]["subagent"]["enum"] == ["developer", "evaluator"]
        assert "dispatch_experiment_development" not in tool_names
        assert "dispatch_experiment_evaluation" not in tool_names
        finish = next(item for item in tools if item.name == "finish_experiment")
        assert set(finish.input_schema["properties"]) == {
            "experiment_id",
            "metrics",
        }

    asyncio.run(inspect_tools())


def test_mcp_and_shared_operation_return_identical_results() -> None:
    """MCP preserves the shared JSON-string operation result."""
    experiments, subagents, judge_inbox = _services()
    operations = ExperimentOperations(experiments, subagents)

    async def compare_results() -> None:
        expected = await operations.list_experiments()
        expected_metrics = await operations.list_experiment_metrics()
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            result = await client.call_tool("list_experiments", {})
            metrics = await client.call_tool("list_experiment_metrics", {})
        assert result.data == expected
        assert json.loads(result.data) == []
        assert metrics.data == expected_metrics
        assert json.loads(metrics.data) == []

    asyncio.run(compare_results())


def test_mcp_adds_a_message_without_dispatching_a_worker() -> None:
    """Managers can persist instructions independently of a board transition."""
    experiments, subagents, judge_inbox = _services()
    message = ConversationMessage(id="message-1", author="user", content="Try a smaller model.")
    experiments.add_message.return_value = message
    experiments.dispatch = AsyncMock()

    async def call_tool() -> None:
        """Read the attributed message returned by the transport."""
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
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
    experiments, subagents, judge_inbox = _services()
    experiments.get_messages.return_value = [ConversationMessage(author="user", content="First.\nSecond.")]

    async def read_pages() -> None:
        """Read adjacent pages and reject an over-budget request."""
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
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
    experiments, subagents, judge_inbox = _services()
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
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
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

    asyncio.run(call_tool())
    experiments.dispatch.assert_awaited_once_with(
        "experiment-1",
        subagent,
        message=message,
        thread_id=thread_id,
        action_id=None,
        message_author="user",
        message_id="dispatch-message-1",
    )
    if subagent == "evaluator":
        judge_inbox.clear_blocked_for_experiment.assert_called_once_with("experiment-1")
        judge_inbox.clear_blocked_for_thread.assert_not_called()
    else:
        judge_inbox.clear_blocked_for_thread.assert_called_once_with(thread_id)
        judge_inbox.clear_blocked_for_experiment.assert_not_called()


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
    """Missing fields and unsupported worker names fail before reaching the service."""
    experiments, subagents, judge_inbox = _services()
    experiments.dispatch = AsyncMock()

    async def call_tool() -> None:
        """Inspect schema rejections through the actual MCP transport."""
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            result = await client.call_tool("dispatch_experiment", arguments, raise_on_error=False)
        assert result.is_error is True

    asyncio.run(call_tool())
    experiments.dispatch.assert_not_awaited()
    judge_inbox.clear_blocked_for_thread.assert_not_called()
    judge_inbox.clear_blocked_for_experiment.assert_not_called()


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
    """Invalid argument combinations cannot launch a worker, mutate state, or clear blocks."""
    _mock_experiments, subagents, judge_inbox = _services()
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
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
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
    judge_inbox.clear_blocked_for_thread.assert_not_called()
    judge_inbox.clear_blocked_for_experiment.assert_not_called()


def test_mcp_rejects_non_json_metric_values_before_finalization() -> None:
    """The MCP boundary does not coerce booleans into numeric metrics."""
    experiments, subagents, judge_inbox = _services()

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            result = await client.call_tool(
                "finish_experiment",
                {"experiment_id": "experiment-1", "metrics": {"mean_total_cost": True}},
                raise_on_error=False,
            )

        assert result.is_error is True
        assert "finite JSON numbers" in result.content[0].text

    asyncio.run(call_tool())
    experiments.finalize.assert_not_called()


def test_mcp_preserves_service_rejection_messages() -> None:
    """Service validation messages remain visible with the MCP error flag."""
    experiments, subagents, judge_inbox = _services()
    experiments.create.side_effect = ValueError("invalid slug")

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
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
    experiments, subagents, judge_inbox = _services()
    experiments.dispatch = AsyncMock(
        side_effect=SubagentNotConnectedError(
            "ACP initialization failed for subagent developer: Connection closed\n"
            "ACP subprocess stderr:\nnpm error package not found"
        )
    )

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            result = await client.call_tool(
                "dispatch_experiment",
                {"experiment_id": "experiment-1", "subagent": "developer", "message": "Implement the plan."},
                raise_on_error=False,
            )
        assert result.is_error is True
        assert "Connection closed" in result.content[0].text
        assert "npm error package not found" in result.content[0].text

    asyncio.run(call_tool())


def test_experiment_operations_clear_recovered_and_terminal_judge_blocks() -> None:
    """Successful redispatch and terminal transitions remove stale judge blocks."""
    experiments, subagents, judge_inbox = _services()
    experiment = MagicMock()
    experiment.id = "experiment-1"
    experiment.model_dump.return_value = {"id": "experiment-1"}
    job = MagicMock()
    job.model_dump.return_value = {"run_id": "run-2", "thread_id": "thread-1"}
    experiments.get.return_value = experiment
    experiments.dispatch = AsyncMock(return_value=job)
    experiments.restart = AsyncMock(return_value=experiment)
    experiments.delete.return_value = experiment
    experiments.cancel = AsyncMock(return_value=experiment)
    experiments.finalize.return_value = experiment
    operations = ExperimentOperations(experiments, subagents, judge_inbox)

    async def apply_operations() -> None:
        await operations.dispatch_experiment(
            "experiment-1",
            "developer",
            message="Retry the work.",
            thread_id="thread-1",
        )
        await operations.cancel_experiment("experiment-1")
        await operations.restart_experiment("experiment-1")
        await operations.delete_experiment("experiment-1")
        await operations.finish_experiment(
            "experiment-1",
            {},
        )

    asyncio.run(apply_operations())

    judge_inbox.clear_blocked_for_thread.assert_called_once_with("thread-1")
    assert judge_inbox.clear_blocked_for_experiment.call_count == 4


def test_mcp_exposes_judge_recovery_through_arena() -> None:
    """Manager recovery reads and mutations cross the Arena boundary."""
    experiments, subagents, judge_inbox = _services()
    item = MagicMock()
    item.model_dump.return_value = {"event_id": "event-1", "status": "blocked"}
    judge_inbox.list_blocked.return_value = [item]
    judge_inbox.resume.return_value = item

    async def call_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            listed = await client.call_tool(
                "list_blocked_judge_items",
                {"experiment_id": "experiment-1"},
            )
            resumed = await client.call_tool(
                "resume_judge_item",
                {"event_id": "event-1"},
            )

        assert json.loads(listed.data) == [{"event_id": "event-1", "status": "blocked"}]
        assert resumed.data == "success"
        judge_inbox.list_blocked.assert_called_once_with("experiment-1")
        judge_inbox.resume.assert_called_once_with("event-1")

    asyncio.run(call_tools())


def test_mcp_exposes_finish_and_block_experiment_tools() -> None:
    """Managers can finish successful experiments or create a judge block."""
    experiments, subagents, judge_inbox = _services()
    experiment = MagicMock()
    experiment.model_dump.return_value = {"id": "experiment-1", "status": "SUCCESS"}
    experiments.finalize.return_value = experiment
    item = MagicMock()
    item.event_id = "event-1"
    judge_inbox.block_experiment.return_value = item

    async def call_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            finished = await client.call_tool(
                "finish_experiment",
                {
                    "experiment_id": "experiment-1",
                    "metrics": {
                        "mean_total_cost": 100.0,
                        "mean_fill_rate_percentage": 98.0,
                        "mean_service_level_percentage": 97.0,
                        "total_cost_std": 4.0,
                        "cvar_95_total_cost": 110.0,
                    },
                },
            )
            blocked = await client.call_tool(
                "block_experiment",
                {"experiment_id": "experiment-1", "message": "Restore the model endpoint."},
            )

        assert finished.data == "success"
        assert finished.is_error is False
        assert blocked.data == "success"

    asyncio.run(call_tools())

    experiments.finalize.assert_called_once()
    judge_inbox.block_experiment.assert_called_once_with("experiment-1", "Restore the model endpoint.")


def test_mcp_exposes_subagent_permission_decisions_through_arena() -> None:
    """MCP lists pending choices and submits the user's selected option."""
    experiments, subagents, judge_inbox = _services()
    permission = MagicMock()
    permission.model_dump.return_value = {
        "run_id": "run-1",
        "permission_id": "permission-1",
        "tool_status": "pending",
        "permission_options": [{"option_id": "allow-once", "name": "Allow once", "kind": "allow_once"}],
    }
    subagents.list_pending_permissions.return_value = [permission]

    async def call_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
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
    experiments, subagents, judge_inbox = _services()
    for method in ("pause", "restart", "cancel"):
        setattr(experiments, method, AsyncMock())

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            result = await client.call_tool(tool_name, {"experiment_id": "experiment-1"})
        assert result.data == "success"
        assert result.is_error is False

    asyncio.run(call_tool())
    method = getattr(experiments, tool_name.removesuffix("_experiment"))
    assert method.call_count == 1


def test_mcp_preserves_finalization_errors() -> None:
    """A rejected finalization must retain its error rather than acknowledge success."""
    experiments, subagents, judge_inbox = _services()
    experiments.finalize.side_effect = ValueError("Report is missing.")

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            result = await client.call_tool(
                "finish_experiment", {"experiment_id": "experiment-1", "metrics": {}}, raise_on_error=False
            )
        assert result.is_error is True
        assert result.content[0].text == "Report is missing."

    asyncio.run(call_tool())
    judge_inbox.clear_blocked_for_experiment.assert_not_called()


@pytest.mark.parametrize("tool_name", ["pause_experiment", "cancel_experiment", "restart_experiment", "stop_subagent"])
@pytest.mark.parametrize("rejected", [False, True], ids=["success", "rejected"])
def test_lifecycle_actions_clear_judge_blocks_only_after_success(tool_name: str, rejected: bool) -> None:
    """Explicit lifecycle recovery clears blocks only after the action succeeds."""
    experiments, subagents, judge_inbox = _services()
    if tool_name == "stop_subagent":
        owner = subagents
        method_name = "stop_thread"
        arguments = {"subagent_name": "developer", "thread_id": "thread-1"}
        clear = judge_inbox.clear_blocked_for_thread
        identifier = "thread-1"
    else:
        owner = experiments
        method_name = tool_name.removesuffix("_experiment")
        arguments = {"experiment_id": "experiment-1"}
        clear = judge_inbox.clear_blocked_for_experiment
        identifier = "experiment-1"
    method = AsyncMock(side_effect=ValueError("Cannot perform this action.") if rejected else None)
    setattr(owner, method_name, method)

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            result = await client.call_tool(tool_name, arguments, raise_on_error=False)
        assert result.is_error is rejected

    asyncio.run(call_tool())
    method.assert_awaited_once()
    if rejected:
        clear.assert_not_called()
    else:
        clear.assert_called_once_with(identifier)


def _judge_inbox(tmp_path: Path, experiments: MagicMock, review: object) -> JudgeInboxService:
    """Run MCP review callbacks against the real inbox's action lifecycle."""
    experiments.get.side_effect = lambda experiment_id: Experiment(id=experiment_id, name="Test experiment")
    return JudgeInboxService.from_config(
        graph=SimpleNamespace(ainvoke=review),  # type: ignore[arg-type]
        experiments=experiments,
        event_bus=EventBus(),
        max_concurrent=2,
        registry_path=tmp_path / "judge-inbox",
    )


def _judge_item(experiment_id: str = "experiment-1") -> JudgeInboxItem:
    """Build one completion for the real inbox review boundary."""
    return JudgeInboxItem(event_id=f"run:{experiment_id}", experiment_id=experiment_id, sequence=1, payload={})


def test_judge_mcp_counts_only_successful_actions_and_leaves_manager_unrestricted(tmp_path: Path) -> None:
    """Validation and domain failures permit correction; only successful judge actions spend the allowance."""
    experiments, subagents, _ = _services()
    experiments.finalize.side_effect = [ValueError("Report is missing."), None]
    experiments.cancel = AsyncMock()

    async def review(inputs: object, config: object) -> dict[str, object]:
        del inputs, config
        async with Client(judge) as client:
            assert {tool.name for tool in await client.list_tools()} == JUDGE_LIFECYCLE_TOOL_NAMES | {
                "list_experiment_metrics"
            }
            hidden = await client.call_tool("list_experiments", {}, raise_on_error=False)
            assert hidden.is_error
            assert not (await client.call_tool("list_experiment_metrics", {})).is_error
            inactive = await client.call_tool(
                "cancel_experiment", {"experiment_id": "other-experiment"}, raise_on_error=False
            )
            assert inactive.is_error and "not under review" in inactive.content[0].text
            invalid = await client.call_tool(
                "finish_experiment",
                {"experiment_id": "experiment-1", "metrics": {"mean_total_cost": True}},
                raise_on_error=False,
            )
            assert invalid.is_error and "finite JSON numbers" in invalid.content[0].text
            rejected = await client.call_tool(
                "finish_experiment", {"experiment_id": "experiment-1", "metrics": {}}, raise_on_error=False
            )
            assert rejected.is_error and "Report is missing" in rejected.content[0].text
            finished = await client.call_tool("finish_experiment", {"experiment_id": "experiment-1", "metrics": {}})
            assert not finished.is_error
            duplicate = await client.call_tool(
                "cancel_experiment", {"experiment_id": "experiment-1"}, raise_on_error=False
            )
            assert duplicate.is_error and "already applied" in duplicate.content[0].text
        return {"messages": [AIMessage(content="Finished.")]}

    inbox = _judge_inbox(tmp_path, experiments, review)
    manager = build_mcp_server(experiments, subagents, inbox)
    judge = build_judge_mcp_server(manager, inbox)

    async def scenario() -> None:
        assert await inbox._run_judge(_judge_item()) == "Finished."
        assert experiments.finalize.call_count == 2
        experiments.cancel.assert_not_awaited()
        async with Client(judge) as client:
            inactive = await client.call_tool(
                "cancel_experiment", {"experiment_id": "experiment-1"}, raise_on_error=False
            )
            assert inactive.is_error and "not under review" in inactive.content[0].text
        async with Client(manager) as client:
            for _ in range(2):
                assert not (await client.call_tool("cancel_experiment", {"experiment_id": "experiment-1"})).is_error
        assert experiments.cancel.await_count == 2

    asyncio.run(scenario())


def test_judge_mcp_prevents_overlapping_actions_without_serializing_experiments(tmp_path: Path) -> None:
    """A reserved action blocks another for that experiment while independent reviews can act."""
    experiments, subagents, _ = _services()

    async def scenario() -> None:
        applying = asyncio.Event()
        release = asyncio.Event()

        async def cancel(experiment_id: str) -> None:
            if experiment_id == "experiment-1":
                applying.set()
                await release.wait()

        experiments.cancel = AsyncMock(side_effect=cancel)

        async def review(inputs: object, config: dict[str, object]) -> dict[str, object]:
            del inputs
            experiment_id = cast(dict[str, str], config["configurable"])["thread_id"].split(":")[1]
            async with Client(judge) as client:
                if experiment_id == "experiment-2":
                    await applying.wait()
                    overlap = await client.call_tool(
                        "cancel_experiment", {"experiment_id": "experiment-1"}, raise_on_error=False
                    )
                    assert overlap.is_error and "already in progress" in overlap.content[0].text
                result = await client.call_tool("cancel_experiment", {"experiment_id": experiment_id})
                assert not result.is_error
                if experiment_id == "experiment-2":
                    release.set()
            return {"messages": [AIMessage(content="Cancelled.")]}

        inbox = _judge_inbox(tmp_path, experiments, review)
        judge = build_judge_mcp_server(build_mcp_server(experiments, subagents, inbox), inbox)
        async with asyncio.timeout(5):
            results = await asyncio.gather(
                inbox._run_judge(_judge_item("experiment-1")),
                inbox._run_judge(_judge_item("experiment-2")),
            )
        assert results == ["Cancelled.", "Cancelled."]
        assert experiments.cancel.await_count == 2

    asyncio.run(scenario())



@pytest.mark.parametrize("subagent", ["developer", "evaluator"])
def test_judge_mcp_limits_unified_dispatch_for_each_worker_role(
    tmp_path: Path, subagent: ExperimentSubagent,
) -> None:
    """Both development and official code evaluation spend one judge action allowance."""
    expected_lifecycle_tools = {
        "dispatch_experiment", "finish_experiment", "cancel_experiment", "block_experiment",
    }
    assert expected_lifecycle_tools == JUDGE_LIFECYCLE_TOOL_NAMES
    experiments, subagents, _ = _services()
    job = SubagentJob(subagent=subagent, prompt="Managed worker.")
    experiments.dispatch = AsyncMock(side_effect=[ValueError("Worker handoff is not ready."), job])
    arguments = {"experiment_id": "experiment-1", "subagent": subagent}
    message = "Implement the approved plan."
    arguments["message"] = message

    async def review(inputs: object, config: object) -> dict[str, object]:
        """Dispatch through the restricted MCP endpoint and reject a second action."""
        del inputs, config
        async with Client(judge) as client:
            tools = await client.list_tools()
            assert {tool.name for tool in tools} == JUDGE_LIFECYCLE_TOOL_NAMES | {"list_experiment_metrics"}
            dispatch = next(tool for tool in tools if tool.name == "dispatch_experiment")
            assert dispatch.input_schema["properties"]["subagent"]["enum"] == ["developer", "evaluator"]
            assert "inputs" not in dispatch.input_schema["properties"]
            inactive = await client.call_tool(
                "dispatch_experiment", {**arguments, "experiment_id": "other-experiment"}, raise_on_error=False,
            )
            assert inactive.is_error and "not under review" in inactive.content[0].text
            rejected = await client.call_tool("dispatch_experiment", arguments, raise_on_error=False)
            assert rejected.is_error and "Worker handoff is not ready" in rejected.content[0].text
            scheduled = await client.call_tool("dispatch_experiment", arguments)
            assert not scheduled.is_error
            # The allowance belongs to the review, across both worker roles.
            other_role = "evaluator" if subagent == "developer" else "developer"
            duplicate_arguments = {"experiment_id": "experiment-1", "subagent": other_role}
            if other_role == "developer":
                duplicate_arguments["message"] = "Unexpected additional development."
            duplicate = await client.call_tool("dispatch_experiment", duplicate_arguments, raise_on_error=False)
            assert duplicate.is_error
            assert "already applied" in duplicate.content[0].text
        return {"messages": [AIMessage(content="Worker dispatched.")]}

    inbox = _judge_inbox(tmp_path, experiments, review)
    judge = build_judge_mcp_server(build_mcp_server(experiments, subagents, inbox), inbox)

    assert asyncio.run(inbox._run_judge(_judge_item())) == "Worker dispatched."
    expected_call = call(
        "experiment-1", subagent, message=message, thread_id=None, action_id=None,
        message_author="judge", message_id=None,
    )
    assert experiments.dispatch.await_args_list == [expected_call, expected_call]
