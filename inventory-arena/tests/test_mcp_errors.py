# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify Arena failures cross the manager MCP transport as recoverable tool errors."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp import Client

from inventory_arena.services.api.mcp import build_mcp_server
from inventory_arena.services.experiments.errors import ExperimentNotFoundError
from inventory_arena.services.experiments.operations import ExperimentOperations
from inventory_arena.services.subagents import SubagentSteeringCapability, SubagentThreadBusyError

_CASES = [
    ("list_experiments", {}, "experiments", "list_all", False),
    ("list_experiment_metrics", {}, "experiments", "list_metric_definitions", False),
    ("get_experiment", {"experiment_id": "missing"}, "experiments", "get", False),
    ("get_experiment_activity", {"experiment_id": "missing"}, "experiments", "get", False),
    ("get_experiment_messages", {"experiment_id": "missing"}, "experiments", "get_messages", False),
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
    ("delete_experiment", {"experiment_id": "missing"}, "experiments", "delete", True),
    ("cancel_experiment", {"experiment_id": "missing"}, "experiments", "cancel", True),
    ("finish_experiment", {"experiment_id": "missing"}, "experiments", "finish", True),
    ("block_experiment", {"experiment_id": "missing", "message": "help"}, "experiments", "block", True),
    ("retry_experiment", {"experiment_id": "missing"}, "experiments", "retry", True),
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
    (
        "steer_subagent",
        {"run_id": "missing", "message": "Use the smaller model.", "message_id": "steer-1"},
        "experiments",
        "steer",
        True,
    ),
    (
        "stop_and_send_subagent",
        {"run_id": "missing", "message": "Export now.", "message_id": "send-1"},
        "experiments",
        "stop_and_send",
        True,
    ),
]


@pytest.mark.parametrize("tool_name,args,owner,method,is_async", _CASES, ids=[case[0] for case in _CASES])
def test_every_arena_tool_reports_failures(tool_name, args, owner, method, is_async) -> None:
    """Caught domain rejections and uncaught service errors both set isError."""
    services = {name: MagicMock() for name in ("experiments", "subagents")}
    services["subagents"].list_jobs.return_value = []
    services["subagents"].list_subagents.return_value = []
    error = ExperimentNotFoundError("missing")
    failing = (AsyncMock if is_async else MagicMock)(side_effect=error)
    setattr(services[owner], method, failing)

    async def run() -> None:
        server = build_mcp_server(services["experiments"], services["subagents"])
        async with Client(server) as client:
            assert {tool.name for tool in await client.list_tools()} == {case[0] for case in _CASES}
            result = await client.call_tool(tool_name, args, raise_on_error=False)
        assert result.is_error is True
        assert result.content[0].text

    asyncio.run(run())
    assert failing.call_count == 1


def test_query_error_field_is_data_not_a_tool_failure() -> None:
    """Recorded errors in successful query results do not change MCP status."""
    experiments, subagents = MagicMock(), MagicMock()
    payload = {"run_id": "run-1", "error": "A previously recorded failure."}
    subagents.get_job.return_value.model_dump.return_value = payload
    subagents.steering_status.return_value = SubagentSteeringCapability(supported=False, reason="The run ended.")

    async def run() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool("get_subagent_job", {"run_id": "run-1"})
        assert result.is_error is False
        assert json.loads(result.content[0].text) == {
            **payload,
            "steering_status": {"supported": False, "connection_generation": None, "reason": "The run ended."},
        }

    asyncio.run(run())


def test_operations_propagate_original_service_rejections() -> None:
    """Shared operations leave the original exception for each transport to handle."""
    experiments, subagents = MagicMock(), MagicMock()
    cause = ValueError("Report is missing.")
    experiments.finish = AsyncMock(side_effect=cause)
    operations = ExperimentOperations(experiments, subagents)

    with pytest.raises(ValueError) as raised:
        asyncio.run(operations.finish_experiment("experiment-1"))

    assert raised.value is cause


def test_mcp_preserves_busy_thread_message() -> None:
    """Busy-thread errors identify the active work and explain how to stop it."""
    experiments, subagents = MagicMock(), MagicMock()
    error = SubagentThreadBusyError("developer", "thread-1", ("active-run",))
    experiments.dispatch = AsyncMock(side_effect=error)

    async def run() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "dispatch_experiment",
                {"experiment_id": "experiment-1", "subagent": "developer"},
                raise_on_error=False,
            )
        assert result.is_error
        assert result.content[0].text == str(error)
        assert "thread-1" in result.content[0].text
        assert "active-run" in result.content[0].text
        assert "stop_subagent" in result.content[0].text

    asyncio.run(run())
