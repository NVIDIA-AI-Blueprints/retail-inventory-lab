# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify Arena failures cross MCP and the judge adapter as recoverable tool errors."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp import Client
from langchain.mcp import MCPAdapter
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from inventory_arena.agent import judge
from inventory_arena.services.api.mcp import build_judge_mcp_server, build_mcp_server
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments.models import Experiment
from inventory_arena.services.experiments.operations import ExperimentOperations
from inventory_arena.services.experiments.service import ExperimentNotFoundError, ExperimentParentRequiredError
from inventory_arena.services.inbox import JudgeInboxItem, JudgeInboxService
from inventory_arena.services.subagents import SubagentThreadBusyError

_CASES = [
    ("list_experiments", {}, "experiments", "list_all", False),
    ("list_experiment_metrics", {}, "experiments", "list_metric_definitions", False),
    ("get_experiment", {"experiment_id": "missing"}, "experiments", "get", False),
    ("get_experiment_activity", {"experiment_id": "missing"}, "experiments", "get", False),
    (
        "add_experiment_message",
        {"experiment_id": "missing", "content": "Use the smaller model."},
        "experiments",
        "add_message",
        False,
    ),
    ("create_experiment", {"name": "test", "slug": "test"}, "experiments", "create", False),
    ("update_experiment", {"experiment_id": "missing"}, "experiments", "update", False),
    ("pause_experiment", {"experiment_id": "missing"}, "experiments", "pause", True),
    ("restart_experiment", {"experiment_id": "missing"}, "experiments", "restart", True),
    ("delete_experiment", {"experiment_id": "missing"}, "experiments", "delete", False),
    ("cancel_experiment", {"experiment_id": "missing"}, "experiments", "cancel", True),
    ("finish_experiment", {"experiment_id": "missing", "metrics": {}}, "experiments", "finalize", False),
    ("block_experiment", {"experiment_id": "missing", "message": "help"}, "inbox", "block_experiment", False),
    (
        "dispatch_experiment",
        {"experiment_id": "missing", "subagent": "developer", "message": "work"},
        "experiments",
        "dispatch",
        True,
    ),
    (
        "dispatch_experiment",
        {"experiment_id": "missing", "subagent": "evaluator"},
        "experiments",
        "dispatch",
        True,
    ),
    (
        "continue_experiment_job",
        {"experiment_id": "missing", "run_id": "missing", "message": "work"},
        "experiments",
        "continue_job",
        True,
    ),
    ("list_subagents", {}, "subagents", "list_subagents", False),
    ("get_subagent_status", {"subagent_name": "missing"}, "subagents", "subagent_status", False),
    ("get_subagent_job", {"run_id": "missing"}, "subagents", "get_job", False),
    ("list_subagent_jobs", {}, "subagents", "list_jobs", False),
    ("list_pending_subagent_permissions", {}, "subagents", "list_pending_permissions", False),
    (
        "resolve_subagent_permission",
        {"run_id": "missing", "permission_id": "missing", "option_id": "missing"},
        "subagents",
        "resolve_permission",
        True,
    ),
    ("stop_subagent", {"subagent_name": "missing", "thread_id": "missing"}, "subagents", "stop_thread", True),
    ("list_blocked_judge_items", {}, "inbox", "list_blocked", False),
    ("resume_judge_item", {"event_id": "missing"}, "inbox", "resume", False),
]


@pytest.mark.parametrize("tool_name,args,owner,method,is_async", _CASES, ids=[case[0] for case in _CASES])
def test_every_arena_tool_reports_failures(tool_name, args, owner, method, is_async) -> None:
    """Caught domain rejections and uncaught service errors both set isError."""
    services = {name: MagicMock() for name in ("experiments", "subagents", "inbox")}
    services["subagents"].list_jobs.return_value = []
    services["subagents"].list_subagents.return_value = []
    error = ExperimentNotFoundError("missing")
    failing = (AsyncMock if is_async else MagicMock)(side_effect=error)
    setattr(services[owner], method, failing)

    async def run() -> None:
        server = build_mcp_server(services["experiments"], services["subagents"], services["inbox"])
        async with Client(server) as client:
            assert {tool.name for tool in await client.list_tools()} == {case[0] for case in _CASES}
            result = await client.call_tool(tool_name, args, raise_on_error=False)
        assert result.is_error is True
        assert result.content[0].text

    asyncio.run(run())
    assert failing.call_count == 1


def test_judge_receives_mcp_error_and_corrects_call(monkeypatch, tmp_path) -> None:
    """The real judge retries failed MCP actions and cannot apply a second one."""
    experiments, subagents = MagicMock(), MagicMock()
    experiments.get.return_value = Experiment(
        id="test", name="Test experiment", plan_md_path=tmp_path / "plan.md", report_md_path=tmp_path / "report.md"
    )
    experiments.finalize.side_effect = [ValueError("Missing required metrics."), None]
    inbox = JudgeInboxService.from_config(
        experiments=experiments,
        event_bus=EventBus(),
        max_concurrent=1,
        registry_path=tmp_path / "inbox",
    )
    responses = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "finish_experiment", "args": {"experiment_id": "test", "metrics": {}}, "id": "bad"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "finish_experiment",
                        "args": {"experiment_id": "test", "metrics": {"cost": 1}},
                        "id": "good",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "finish_experiment",
                        "args": {"experiment_id": "test", "metrics": {"cost": 2}},
                        "id": "duplicate",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    seen = []

    def bind_tools(self, tools, **kwargs):
        def respond(messages):
            seen.append(messages)
            return next(responses)

        return RunnableLambda(respond)

    monkeypatch.setattr(judge.ChatOpenAI, "bind_tools", bind_tools)
    monkeypatch.setattr(judge.config, "REPO_ROOT", tmp_path)

    async def run():
        server = build_judge_mcp_server(build_mcp_server(experiments, subagents, inbox), inbox)
        async with Client(server) as client:
            monkeypatch.setattr(
                judge,
                "MCPAdapter",
                lambda server_url: MCPAdapter(client),
            )
            graph = await judge.build_judge_graph("http://unused/mcp-judge/")
            inbox.set_graph(graph)
            item = JudgeInboxItem(event_id="run-1", experiment_id="test", sequence=1, payload={})
            return await inbox._run_judge(item)

    result = asyncio.run(run())
    errors = [message for message in seen[1] if isinstance(message, ToolMessage)]
    assert errors[-1].status == "error"
    assert "Missing required metrics" in str(errors[-1].content)
    duplicate = next(message for message in seen[-1] if getattr(message, "tool_call_id", None) == "duplicate")
    assert duplicate.status == "error"
    assert "already applied a lifecycle action" in str(duplicate.content)
    assert experiments.finalize.call_count == 2
    assert result == "done"


def test_query_error_field_is_data_not_a_tool_failure() -> None:
    """Recorded errors in successful query results do not change MCP status."""
    experiments, subagents, inbox = MagicMock(), MagicMock(), MagicMock()
    payload = {"run_id": "run-1", "error": "A previously recorded failure."}
    subagents.get_job.return_value.model_dump.return_value = payload

    async def run() -> None:
        async with Client(build_mcp_server(experiments, subagents, inbox)) as client:
            result = await client.call_tool("get_subagent_job", {"run_id": "run-1"})
        assert result.is_error is False
        assert json.loads(result.content[0].text) == payload

    asyncio.run(run())


def test_operations_propagate_original_service_rejections() -> None:
    """Shared operations leave the original exception for each transport to handle."""
    experiments, subagents = MagicMock(), MagicMock()
    cause = ValueError("Missing required metrics.")
    experiments.finalize.side_effect = cause
    operations = ExperimentOperations(experiments, subagents)

    with pytest.raises(ValueError) as raised:
        asyncio.run(operations.finish_experiment("experiment-1", {}))

    assert raised.value is cause


def test_mcp_formats_service_rejection_with_recovery_details() -> None:
    """MCP adds actionable context directly to the original service failure."""
    experiments, subagents, inbox = MagicMock(), MagicMock(), MagicMock()
    experiments.finalize.side_effect = ValueError("Missing required metrics.")

    async def run() -> None:
        async with Client(build_mcp_server(experiments, subagents, inbox)) as client:
            result = await client.call_tool(
                "finish_experiment", {"experiment_id": "experiment-1", "metrics": {}}, raise_on_error=False,
            )
        assert result.is_error
        details = json.loads(result.content[0].text)
        assert details["error"] == "Missing required metrics."
        assert details["experiment_id"] == "experiment-1"
        assert details["finalized"] is False
        assert details["suggested_action"]

    asyncio.run(run())


@pytest.mark.parametrize(
    ("tool", "arguments", "error", "expected"),
    [
        (
            "create_experiment", {"name": "Child", "slug": "child"},
            ExperimentParentRequiredError(["parent-1", "parent-2"]),
            {"created": False, "slug": "child", "available_parent_ids": ["parent-1", "parent-2"]},
        ),
        (
            "dispatch_experiment", {"experiment_id": "experiment-1", "subagent": "developer"},
            SubagentThreadBusyError("developer", "thread-1", ("active-run",)),
            {"scheduled": False, "thread_id": "thread-1", "active_run_ids": ["active-run"]},
        ),
    ],
)
def test_mcp_preserves_domain_recovery_fields(tool, arguments, error, expected) -> None:
    """Original domain exceptions retain the identifiers needed to correct a call."""
    experiments, subagents, inbox = MagicMock(), MagicMock(), MagicMock()
    if tool == "dispatch_experiment":
        experiments.dispatch = AsyncMock(side_effect=error)
    else:
        experiments.create.side_effect = error

    async def run() -> None:
        async with Client(build_mcp_server(experiments, subagents, inbox)) as client:
            result = await client.call_tool(tool, arguments, raise_on_error=False)
        assert result.is_error
        details = json.loads(result.content[0].text)
        assert {key: details[key] for key in expected} == expected
        assert details["suggested_action"]

    asyncio.run(run())
